"""Demo-only event observation helpers; CUDA completion waits on a daemon thread."""

from contextlib import contextmanager
import functools
import time


class EventDrain:
    def __init__(self, emit):
        import torch

        self.device = torch.cuda.current_device()
        self.emit = emit
        # A dedicated daemon worker avoids waiting on CUDA in the denoising loop.
        import queue
        import threading

        self.queue = queue.Queue()
        self.pending = []
        self.thread = threading.Thread(target=self._run, name="h3-demo-events", daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            future, first, last, kind, value = self.queue.get()
            if future.set_running_or_notify_cancel():
                # Future records failures; drain re-raises them on the request thread.
                def compute():
                    import torch

                    torch.cuda.set_device(self.device)
                    last.synchronize()
                    self.emit(kind, dict(value, cuda_span_s=first.elapsed_time(last) / 1000))

                # This boundary must surface CUDA failures rather than strand a drain.
                try:
                    compute()
                except BaseException as exc:
                    import logging

                    logging.exception("Demo CUDA event completion failed")
                    future.set_exception(exc)
                    raise
                else:
                    future.set_result(None)

    def submit(self, first, last, kind, value):
        from concurrent.futures import Future

        future = Future()
        self.pending.append(future)
        self.queue.put((future, first, last, kind, value))

    def drain(self):
        pending, self.pending = self.pending, []
        for future in pending:
            future.result()


def denoise_hook(module, observer):
    original = module.MiniMaxH3DenoisingStage._profile_denoising_step

    @contextmanager
    def measured(self, step_index, *, batch):
        import torch

        first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start = time.perf_counter()
        first.record()
        with original(self, step_index, batch=batch):
            yield
        last.record()
        observer._demo_drain().submit(
            first,
            last,
            "H3_DEMO_STEP",
            dict(
                request_id=observer._request_id(batch),
                rank=observer._rank(),
                step=step_index,
                steps_total=batch.num_inference_steps,
                host_wall_s=time.perf_counter() - start,
                end_unix=time.time(),
            ),
        )

    module.MiniMaxH3DenoisingStage._profile_denoising_step = measured
    original_layout = module._build_packed_layout

    @functools.wraps(original_layout)
    def packed(ctx, emb, **kwargs):
        value = original_layout(ctx, emb, **kwargs)
        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            get_sequence_parallel_world_size,
        )

        grid = list(value["stream_layout"]["target_shape"])
        video = grid[0] * grid[1] * grid[2]
        keyframes = (
            len(ctx.keyframe_frame_indices) * grid[1] * grid[2]
            if ctx.keyframe_frame_indices is not None
            else 0
        )
        audio = ctx.audio_t * 2
        visual_total = int(value["img_pos"].numel())
        audio_total = int(value["audio_pos"].numel())
        text = int(value["text_pos"].numel())
        observer.emit(
            "H3_DEMO_LAYOUT",
            dict(
                request_id=observer._REQUEST.get(),
                rank=observer._rank(),
                task=ctx.plan.task,
                text_rows=text,
                keyframe_rows=keyframes,
                reference_visual_rows=visual_total - video - keyframes,
                reference_audio_rows=audio_total - audio,
                audio_rows=audio,
                video_rows=video,
                used=text + visual_total + audio_total,
                seq_len=value["seq_len"],
                local_rows=value["seq_len"] // get_sequence_parallel_world_size(),
                video_grid=grid,
            ),
        )
        return value

    module._build_packed_layout = packed
