"use strict";
const strings = {
  "zh": {
    "switchLanguage": "English",
    "encoderLimit": "T2VA prompt 为 {count} 个 tokenizer token，超过 FL2VA/text_encoder/config.json 的 text_config.max_position_embeddings 上限 {limit}。",
    "on": "开启",
    "off": "关闭",
    "compareWork": "比较同组运行",
    "keyframeRows": "关键帧行数",
    "referenceVisualRows": "参考视觉行数",
    "referenceAudioRows": "参考音频行数",
    "textConditionNote": "FL2VA / Ref2VA 的文本行数包含条件图片 / 视频的 VLM token；此数值为 Text Encoder 总数，未单独拆分。",
    "na": "不适用",
    "rowUnit": "行",
    "frameUnit": "帧",
    "fpsUnit": "帧/秒",
    "tokenUnit": "个 token",
    "hzUnit": "赫兹",
    "conditions": "条件素材",
    "downloadShare": "下载占请求至下载总时间",
    "stripNote": "编号对应阶段；微小段放大显示，真实占比见提示",
    "otherStage": "其他阶段",
    "title": "加速推理 · 客户演示",
    "theme": "明暗模式",
    "input": "01 / 输入与配置",
    "prompt": "prompt（原文直接编码）",
    "preset": "载入官方示例",
    "reference": "参考素材",
    "first": "首帧",
    "last": "尾帧",
    "image": "图片",
    "video": "视频",
    "videoAudio": "视频 + 音轨",
    "audio": "音频",
    "upload": "上传素材",
    "spec": "视频规格",
    "duration": "时长 / 秒",
    "aspect": "画幅",
    "edge": "短边 / 像素",
    "steps": "Denoising 步数",
    "seed": "random seed",
    "quality": "质量策略",
    "reset": "恢复推荐配置",
    "options": "五项加速选项",
    "predictor": "Veda 预测器",
    "generate": "生成视频",
    "progress": "02 / 实时进度",
    "cancel": "取消任务",
    "result": "03 / 生成结果",
    "pipeline": "推理流水线 · 操作 / 数据形状 / 实测时间",
    "stepChart": "每步 Denoising CUDA 跨度 / 秒",
    "history": "04 / 历史与比较",
    "refresh": "刷新",
    "comparisonNote": "同组运行匹配任务、prompt、目标规格、步数、random seed 及素材 SHA256（含类型、角色与帧位置）；请求 Latency 不含服务准备。",
    "footer": "MiniMax H3 · 单服务 FIFO 队列 · 蓝色：并行布局，橙色：Veda Sparse Attention，绿色：三层无损优化。报告数值来自 host 01，仅精确匹配配置时显示。",
    "t2va": "文生视频",
    "fl2va": "首尾帧 FL2VA",
    "ref2va": "参考 R2VA",
    "tokens": "文本 token",
    "unknown": "Encoding 后可知",
    "remove": "移除",
    "table": "表格",
    "chart": "图表",
    "seconds": "秒",
    "restart": "需要重启服务（冷加载可能约 10 分钟）",
    "reuse": "复用当前服务",
    "report": "报告参考",
    "queue": "排队",
    "queued": "排队中",
    "numaRequirement": "Copy Engine 传输要求驱逐模型缓存后每个 NUMA 节点至少有 {minimum} GiB 可用内存；{nodes}",
    "workerExited": "推理服务工作进程 {pid} 已退出或成为僵尸进程（状态：{state}）",
    "requestExecutionError": "请求 {id} 执行失败：",
    "numaBefore": "NUMA 可用内存（准备前，GiB）",
    "numaAfter": "NUMA 可用内存（准备后，GiB）",
    "numa_preparation": "服务准备：检查 Copy Engine 传输所需的 NUMA 可用内存",
    "cache_eviction": "服务准备：驱逐模型文件缓存；下次冷加载约需 8 分钟（约 170 MB/s）",
    "preparing_server": "准备服务",
    "running": "生成中",
    "finalizing": "验证与封装",
    "completed": "已完成",
    "failed": "失败",
    "cancelled": "已取消",
    "stopped": "服务已停止",
    "stopping": "停止旧服务",
    "launching": "启动服务",
    "loading": "加载模型",
    "ready": "服务就绪",
    "cold": "冷请求：服务（重）启后的首次请求含一次性 JIT / Kernel 初始化（约 10–15 秒，主要在第一步 Denoising）。项目中观察到：首次输出可重复，但与后续相同输入的 MP4 按位不同。",
    "warmup": "系统 warmup",
    "preload": "系统预加载",
    "queue_wait_s": "排队等待",
    "preparation_s": "服务准备（不计入请求）",
    "request_latency_s": "请求到视频就绪",
    "server_inference_s": "服务端推理",
    "download_s": "下载",
    "request_to_download_s": "请求到下载完成",
    "eta": "剩余估计",
    "minimum": "最短",
    "mean": "平均",
    "maximum": "最长",
    "layout": "布局",
    "approximation": "近似",
    "lossless": "三层无损优化",
    "baseline": "Veda 基线",
    "view": "查看",
    "speedup": "加速比",
    "empty": "尚无已完成任务",
    "notMeasured": "未测量",
    "veda_geometry": "该画幅没有 Veda 训练方案",
    "veda_capacity": "prompt 过长：Veda Sparse Attention 的块掩码最多 {limit} 块（约 262,144 行序列），当前需要 {count} 块；可缩短 prompt 或关闭 Veda Sparse Attention。",
    "predictor_missing": "预测器文件尚未就绪",
    "checkpoint_missing": "检查点尚未就绪",
    "short_edge_unvalidated": "非 768 短边尚未验证",
    "dense_transport_unmeasured": "Dense Attention + Copy Engine 传输 未在报告中测量",
    "r2va_preview": "R2VA 预览版：基于 8 步 Turbo 训练，此基础调度与步数的质量未验证",
    "depends": "依赖",
    "service": "服务",
    "noActive": "等待提交任务",
    "target": "目标视频网格",
    "rows": "本地行数",
    "partitionStage": "分区准入",
    "visualStage": "Visual Condition Encoding",
    "audioStage": "Audio Condition Encoding",
    "latentStage": "latent 准备",
    "timestepStage": "时间步准备",
    "summedStages": "汇总阶段",
    "inputStage": "输入",
    "textStage": "Text Encoding",
    "conditionStage": "Condition Encoding",
    "sequenceStage": "Sequence Construction",
    "denoiseStage": "Denoising",
    "decodeStage": "Decoding",
    "outputStage": "输出",
    "inputAction": "prompt、random seed 与参考素材",
    "textAction": "Qwen Text Encoding 与 token refiner",
    "conditionAction": "视觉 / 音频参考 Encoding",
    "sequenceAction": "构造视频、音频、文本 sequence",
    "denoiseAction": "每步运行 50 个 transformer 层",
    "decodeAction": "视频与音频 VAE；流式 MP4",
    "outputAction": "下载并验证 MP4",
    "share": "阶段占比",
    "partial": "实时进度",
    "allRanks": "每步取各 rank 的最大 CUDA 跨度",
    "select": "选择比较",
    "specInvalid": "random seed 必须是 0 到 2^63−1 的整数",
    "preview": "服务器预置素材",
    "unavailable": "不可用",
    "tp2Label": "并行布局",
    "tp2Description": "卡对内 TP，跨卡对 Ulysses SP；关闭时为四卡 TP。算法不变，仅浮点 Reduction 顺序变化。",
    "vedaLabel": "Veda Sparse Attention",
    "vedaDescription": "学习式预测器保留约 10% 视频块；近似计算，输出会变化。",
    "p2pLabel": "Copy Engine 传输",
    "p2pDescription": "跨卡对 All-to-All 经发送方 Host Memory 中转、由 Copy Engine 搬运，不占用 SM；逐字节一致。",
    "p2oLabel": "Output Overlap",
    "p2oDescription": "先算对端所需的 Output 半区并立即发送，同时计算本端半区；逐字节一致。",
    "qkvOffline": "离线逐字节验证",
    "qkvRuntime": "运行时逐字节自检（首次行数；失败则终止）",
    "p2qLabel": "QKV Chunk Overlap",
    "p2qDescription": "QKV 按 token 分成 8 个 Chunk，Projection 与传输形成 Pipeline；逐字节一致。",
    "generalPredictor": "通用 Veda（T2VA 预测器）",
    "r2vaPredictor": "R2VA Veda 预览版（此步数质量未验证）",
    "fourDense": "四卡 TP＋Dense Attention",
    "pairDense": "卡对内 TP＋Dense Attention",
    "fourVeda": "四卡 TP＋Veda 10%",
    "vedaBaseline": "Veda 基线（卡对内 TP＋Veda 10%）",
    "copyReference": "＋Copy Engine 传输",
    "outputReference": "＋Output Overlap",
    "qkvReference": "＋QKV Chunk Overlap",
    "slide": "第 {number} 页"
  },
  "en": {
    "switchLanguage": "简体中文",
    "encoderLimit": "T2VA prompt has {count} tokenizer tokens; exceeds the limit of {limit} from FL2VA/text_encoder/config.json text_config.max_position_embeddings.",
    "on": "On",
    "off": "Off",
    "compareWork": "Compare runs of the same workload",
    "keyframeRows": "Keyframe rows",
    "referenceVisualRows": "Reference visual rows",
    "referenceAudioRows": "Reference audio rows",
    "textConditionNote": "For FL2VA / Ref2VA, text rows include VLM tokens from conditioning images / video; this is the encoder total, with no separate split available.",
    "na": "n/a",
    "rowUnit": "rows",
    "frameUnit": "frames",
    "fpsUnit": "fps",
    "tokenUnit": "tokens",
    "hzUnit": "Hz",
    "conditions": "Conditions",
    "downloadShare": "Download share of request through download",
    "stripNote": "Numbers identify stages; tiny segments are enlarged. Hover for true shares.",
    "otherStage": "Other stage",
    "title": "Accelerated inference · Customer demo",
    "theme": "Light / dark",
    "input": "01 / Inputs & configuration",
    "prompt": "Prompt (encoded verbatim)",
    "preset": "Load official example",
    "reference": "Reference",
    "first": "First frame",
    "last": "Last frame",
    "image": "Image",
    "video": "Video",
    "videoAudio": "Video + soundtrack",
    "audio": "Audio",
    "upload": "Upload media",
    "spec": "Video specification",
    "duration": "Duration / seconds",
    "aspect": "Aspect ratio",
    "edge": "Short edge / pixels",
    "steps": "Denoising steps",
    "seed": "random seed",
    "quality": "Quality policy",
    "reset": "Restore recommended spec",
    "options": "Five acceleration options",
    "predictor": "Veda predictor",
    "generate": "Generate video",
    "progress": "02 / Live progress",
    "cancel": "Cancel job",
    "result": "03 / Result",
    "pipeline": "Pipeline · operation / shape / measured time",
    "stepChart": "Denoising CUDA span per step / seconds",
    "history": "04 / History & comparison",
    "refresh": "Refresh",
    "comparisonNote": "Same workload matches task, prompt, target, steps, seed and material SHA256 (including type, role and frame position); request latency excludes service preparation.",
    "footer": "MiniMax H3 · One service, FIFO queue · Blue: Parallel layout; orange: Veda Sparse Attention; green: three lossless optimizations. Report measurements are from host 01 and shown only for exact matches.",
    "t2va": "Text to video",
    "fl2va": "Keyframes FL2VA",
    "ref2va": "References R2VA",
    "tokens": "Text tokens",
    "unknown": "Known after encoding",
    "remove": "Remove",
    "table": "Table",
    "chart": "Chart",
    "seconds": "seconds",
    "restart": "Service restart needed (cold loading may take about 10 minutes)",
    "reuse": "Reuse current service",
    "report": "Report reference",
    "queue": "Queue",
    "queued": "Queued",
    "numaRequirement": "Copy Engine transport requires at least {minimum} GiB free memory on every NUMA node after model cache eviction; {nodes}",
    "workerExited": "Inference server worker {pid} exited or became a zombie (state: {state})",
    "requestExecutionError": "Error executing request {id}:",
    "numaBefore": "NUMA free memory before preparation (GiB)",
    "numaAfter": "NUMA free memory after preparation (GiB)",
    "numa_preparation": "Service preparation: checking NUMA free memory for Copy Engine transport",
    "cache_eviction": "Service preparation: evicting model file cache; next cold load takes about 8 minutes (~170 MB/s)",
    "preparing_server": "Preparing service",
    "running": "Generating",
    "finalizing": "Validating output",
    "completed": "Completed",
    "failed": "Failed",
    "cancelled": "Cancelled",
    "stopped": "Service stopped",
    "stopping": "Stopping old service",
    "launching": "Launching service",
    "loading": "Loading model",
    "ready": "Service ready",
    "cold": "The first request after a service (re)start includes one-time JIT / kernel setup (~10–15 seconds, mostly in the first denoising step). Project observations: its MP4 is deterministic but can differ bit-wise from later identical requests.",
    "warmup": "System warmup",
    "preload": "System preload",
    "queue_wait_s": "Queue wait",
    "preparation_s": "Service preparation (excluded)",
    "request_latency_s": "Request to video ready",
    "server_inference_s": "Server inference",
    "download_s": "Download",
    "request_to_download_s": "Request to download",
    "eta": "Estimated remaining",
    "minimum": "Min",
    "mean": "Mean",
    "maximum": "Max",
    "layout": "Layout",
    "approximation": "Approximation",
    "lossless": "three lossless optimizations",
    "baseline": "Veda baseline",
    "view": "View",
    "speedup": "Speedup",
    "empty": "No completed jobs yet",
    "notMeasured": "Not measured",
    "veda_geometry": "No trained Veda plan for this geometry",
    "veda_capacity": "prompt is too long: the Veda Sparse Attention block mask supports at most {limit} blocks (about 262,144 sequence rows); this request needs {count} blocks. Shorten the prompt or turn off Veda Sparse Attention.",
    "predictor_missing": "Predictor file is not ready",
    "checkpoint_missing": "Checkpoint is not ready",
    "short_edge_unvalidated": "Short edges other than 768 are unvalidated",
    "dense_transport_unmeasured": "Dense Attention + Copy Engine transport was not measured in the report",
    "r2va_preview": "R2VA preview: trained with 8-step Turbo; quality is unvalidated on this base schedule and step count",
    "depends": "Requires",
    "service": "Service",
    "noActive": "Waiting for a job",
    "target": "Target video grid",
    "rows": "Local rows",
    "partitionStage": "Partition admission",
    "visualStage": "Visual Condition Encoding",
    "audioStage": "Audio Condition Encoding",
    "latentStage": "Latent preparation",
    "timestepStage": "Timestep preparation",
    "summedStages": "Summed stages",
    "inputStage": "Input",
    "textStage": "Text Encoding",
    "conditionStage": "Condition Encoding",
    "sequenceStage": "Sequence Construction",
    "denoiseStage": "Denoising",
    "decodeStage": "Decoding",
    "outputStage": "Output",
    "inputAction": "Prompt, seed and reference media",
    "textAction": "Qwen text encoder and token refiner",
    "conditionAction": "Visual / audio reference encoding",
    "sequenceAction": "Pack video, audio and text sequences",
    "denoiseAction": "50 transformer layers per step",
    "decodeAction": "Video / audio VAEs; streaming MP4",
    "outputAction": "Download and validate MP4",
    "share": "Stage share",
    "partial": "Live progress",
    "allRanks": "Maximum CUDA span across ranks for each step",
    "select": "Select comparison",
    "specInvalid": "Seed must be an integer from 0 to 2^63−1",
    "preview": "Server preset media",
    "unavailable": "Unavailable",
    "tp2Label": "Parallel layout",
    "tp2Description": "Intra-pair TP with cross-pair Ulysses SP; off = four-GPU TP. Same algorithm; only the floating-point reduction order changes.",
    "vedaLabel": "Veda Sparse Attention",
    "vedaDescription": "A learned predictor keeps about 10% of video blocks; approximation changes the output.",
    "p2pLabel": "Copy Engine transport",
    "p2pDescription": "Cross-pair All-to-All staged through sender Host Memory and moved by copy engines without using SMs; byte-identical.",
    "p2oLabel": "Output Overlap",
    "p2oDescription": "Compute the half the peer needs first and send it while computing the local half; byte-identical.",
    "qkvOffline": "Offline byte validation",
    "qkvRuntime": "Runtime byte self-check (first row count; fails closed)",
    "p2qLabel": "QKV Chunk Overlap",
    "p2qDescription": "Split QKV into 8 token Chunks so Projection and transfer form a pipeline; byte-identical.",
    "generalPredictor": "General Veda (T2VA predictor)",
    "r2vaPredictor": "R2VA Veda preview (quality unvalidated at this step count)",
    "fourDense": "Four-GPU TP + Dense Attention",
    "pairDense": "Intra-pair TP + Dense Attention",
    "fourVeda": "Four-GPU TP + Veda 10%",
    "vedaBaseline": "Veda baseline (intra-pair TP + Veda 10%)",
    "copyReference": "+ Copy Engine transport",
    "outputReference": "+ Output Overlap",
    "qkvReference": "+ QKV Chunk Overlap",
    "slide": "Slide {number}"
  }
};
let polling = false; // A poll cycle is in flight; cycles never overlap.
let catalog = null; // GET /api/config
let lastPlan = null; // Latest POST /api/plan result for the create form.
// Offline record viewer: records/data.js defines window.H3_ARCHIVE and the app becomes read-only.
const ARCHIVE = window.H3_ARCHIVE || null;

// ---- Additional strings for this layout (merged into the shared dictionary above). ----
const extraStrings = {
  zh: {
    navCreate: "生成",
    navJobs: "任务记录",
    newJob: "新建任务",
    taskType: "任务类型",
    promptLabel: "提示词",
    materials: "参考素材",
    addMaterial: "＋ 添加素材",
    role: "用途",
    type: "类型",
    accel: "加速选项",
    advanced: "高级设置",
    currentJob: "当前任务",
    currentEmpty: "提交任务后，这里会显示实时进度和生成结果。",
    viewDetail: "查看完整详情",
    useSettings: "用此设置新建",
    backToJobs: "← 返回任务记录",
    filterAll: "全部",
    filterActive: "进行中",
    showSystem: "显示系统记录",
    compareSelected: "对比所选（{n}）",
    compareTitle: "请求到视频就绪 · 所选任务对比",
    colTime: "时间",
    colTask: "任务",
    colPrompt: "提示词",
    colConfig: "加速配置",
    colStatus: "状态",
    colDuration: "耗时",
    noJobs: "还没有任务。",
    noMatching: "没有符合筛选条件的任务。",
    settings: "生成设置",
    timing: "耗时分析",
    stageBreakdown: "各阶段耗时",
    stepsTitle: "每步去噪耗时",
    fullPrompt: "完整提示词",
    expand: "展开",
    collapse: "收起",
    stepsDone: "去噪进度",
    currentStage: "当前阶段",
    elapsed: "已用时",
    jobId: "任务编号",
    created: "创建时间",
    resolution: "分辨率",
    minutes: "分钟",
    dismiss: "关闭",
    tierCopy: "Veda 基线＋Copy Engine 传输",
    tierOutput: "Veda 基线＋Copy Engine 传输＋Output Overlap",
    tierAll: "五项加速全开",
    predGeneral: "通用 Veda",
    predR2va: "R2VA Veda",
    uploading: "正在上传…",
    checking: "正在检查配置…",
    submitting: "正在提交…",
    serverBusy: "生成中",
    queueLength: "排队 {n}",
    vsSlowest: "相对最慢",
    referenceLine: "报告参考",
    mediaRole: "{label} · {type}",
    phasesTitle: "服务准备过程",
    qkvEvidence: "QKV Chunk Overlap 验证",
    systemRecord: "系统记录",
    planBlocked: "无法生成",
    stepUnit: "步",
    perStep: "秒/步",
    shareLabel: "占比",
    stepLabel: "步",
    deleteRecord: "删除记录",
    deleteSelected: "删除所选（{n}）",
    deleteConfirm: "确定删除这条生成记录吗？删除后不再显示（服务器上会保留一份，可由管理员恢复）。",
    deleteConfirmMany: "确定删除所选的 {n} 条生成记录吗？删除后不再显示（服务器上会保留一份，可由管理员恢复）。",
    sameWorkNone: "没有其他使用相同输入的已完成任务。",
    archiveMode: "离线归档（只读）",
    archiveRecords: "共 {n} 条记录",
    archiveReadOnly: "离线归档是只读的。",
  },
  en: {
    navCreate: "Create",
    navJobs: "Jobs",
    newJob: "New job",
    taskType: "Task",
    promptLabel: "Prompt",
    materials: "Reference materials",
    addMaterial: "+ Add material",
    role: "Use as",
    type: "Type",
    accel: "Acceleration",
    advanced: "Advanced settings",
    currentJob: "Current job",
    currentEmpty: "Submit a job to follow its live progress and result here.",
    viewDetail: "View full details",
    useSettings: "Reuse these settings",
    backToJobs: "← Back to jobs",
    filterAll: "All",
    filterActive: "In progress",
    showSystem: "Show system records",
    compareSelected: "Compare selected ({n})",
    compareTitle: "Request to video ready · selected jobs",
    colTime: "Time",
    colTask: "Task",
    colPrompt: "Prompt",
    colConfig: "Acceleration",
    colStatus: "Status",
    colDuration: "Duration",
    noJobs: "No jobs yet.",
    noMatching: "No jobs match the filter.",
    settings: "Settings",
    timing: "Timing",
    stageBreakdown: "Time by stage",
    stepsTitle: "Denoising time per step",
    fullPrompt: "Full prompt",
    expand: "Expand",
    collapse: "Collapse",
    stepsDone: "Denoising progress",
    currentStage: "Current stage",
    elapsed: "Elapsed",
    jobId: "Job ID",
    created: "Created",
    resolution: "Resolution",
    minutes: "min",
    dismiss: "Dismiss",
    tierCopy: "Veda baseline + Copy Engine transport",
    tierOutput: "Veda baseline + Copy Engine transport + Output Overlap",
    tierAll: "All five accelerations",
    predGeneral: "General Veda",
    predR2va: "R2VA Veda",
    uploading: "Uploading…",
    checking: "Checking configuration…",
    submitting: "Submitting…",
    serverBusy: "Generating",
    queueLength: "Queue {n}",
    vsSlowest: "vs slowest",
    referenceLine: "Report reference",
    mediaRole: "{label} · {type}",
    phasesTitle: "Server preparation",
    qkvEvidence: "QKV Chunk Overlap validation",
    systemRecord: "System record",
    planBlocked: "Cannot generate",
    stepUnit: "steps",
    perStep: "s/step",
    shareLabel: "Share",
    stepLabel: "Step",
    deleteRecord: "Delete record",
    deleteSelected: "Delete selected ({n})",
    deleteConfirm: "Delete this generation record? It will no longer be listed (a copy stays on the server and can be restored by an administrator).",
    deleteConfirmMany: "Delete the {n} selected generation records? They will no longer be listed (copies stay on the server and can be restored by an administrator).",
    sameWorkNone: "No other completed job uses the same input.",
    archiveMode: "Offline archive (read-only)",
    archiveRecords: "{n} records",
    archiveReadOnly: "The offline archive is read-only.",
  },
};
for (const lang of ["zh", "en"]) {
  for (const key of Object.keys(extraStrings[lang]))
    if (key in strings[lang]) throw Error("Duplicate translation key: " + key);
  Object.assign(strings[lang], extraStrings[lang]);
}

// ---- State and small helpers ----
const $ = (id) => document.getElementById(id);
const S = {
  lang: localStorage.getItem("h3demo.lang") || "zh",
  status: null,
  jobs: [],
  task: "t2va",
  options: {},
  conditions: [], // {condition, preview}
  planError: null,
  planBusy: false,
  planRevision: 0,
  activeId: localStorage.getItem("h3demo.active"),
  activeJob: null,
  detail: null,
  selected: new Set(),
  filter: "all",
  showSystem: false,
  comparing: false,
  renderedCurrent: null,
  renderedDetail: null,
};
const TERMINAL = ["completed", "failed", "cancelled"];
const ACTIVE = ["queued", "preparing_server", "running", "finalizing"];
const NS = "http://www.w3.org/2000/svg";

function t(key) {
  if (!(key in strings[S.lang])) throw Error("Missing translation: " + key);
  return strings[S.lang][key];
}
function tf(key, values) {
  return Object.entries(values).reduce((text, [k, v]) => text.replaceAll(`{${k}}`, v), t(key));
}
function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function svg(tag, attrs, text) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}
function shortSeconds(value) {
  if (value == null) return "—";
  const v = Number(value);
  return v >= 120 ? `${(v / 60).toFixed(1)} ${t("minutes")}` : `${v.toFixed(1)} ${t("seconds")}`;
}
function clock(unix) {
  const d = new Date(unix * 1000);
  const pad = (n) => String(n).padStart(2, "0");
  return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}
function roleColour(role) {
  return `var(--${catalog.colour_roles[role]})`;
}
function configColour(o) {
  return `var(--${o.p2p ? "aqua" : o.veda ? "orange" : o.tp2 ? "blue" : "grey"})`;
}

async function api(path, method = "GET", body) {
  const settings = { method, headers: { "X-Requested-With": "h3demo" } };
  if (body !== undefined) {
    settings.headers["Content-Type"] = "application/json";
    // The seed is kept as a decimal string client-side so 64-bit values survive.
    settings.body = JSON.stringify(body).replace(/"seed":"([0-9]+)"/g, '"seed":$1');
  }
  const response = await fetch(path, settings);
  const data = JSON.parse((await response.text()).replace(/"seed"\s*:\s*([0-9]+)/g, '"seed":"$1"'));
  if (!response.ok) throw Error(data.error);
  return data;
}
function invoke(fn) {
  return (...args) => Promise.resolve().then(() => fn(...args)).catch(error);
}
// Server diagnostics are shown with presentation terms, never swallowed.
function customerMessage(message) {
  const memory = message.match(/^Copy Engine transport requires at least ([\d.e+-]+) GiB MemFree on every NUMA node after model cache eviction; (.+)$/);
  if (memory) return t("numaRequirement").replace("{minimum}", memory[1]).replace("{nodes}", memory[2]);
  const worker = message.match(/^Inference server worker (\d+) exited or became a zombie \(state=(.+)\)$/);
  if (worker) return t("workerExited").replace("{pid}", worker[1]).replace("{state}", worker[2]);
  message = message.replace(/^Error executing (?:grouped )?request ([A-Za-z0-9_-]+):/,
    (_, id) => t("requestExecutionError").replace("{id}", id));
  const limit = message.match(/^T2VA prompt has (\d+) tokenizer tokens; exceeds the limit of (\d+) from FL2VA\/text_encoder\/config\.json text_config\.max_position_embeddings$/);
  if (limit) return t("encoderLimit").replace("{count}", limit[1]).replace("{limit}", limit[2]);
  const names = { tp2: "tp2Label", p2p: "p2pLabel", p2o: "p2oLabel", p2q: "p2qLabel", p0: "baseline" };
  return message.replace(/\b(?:tp2|p2p|p2o|p2q|p0)\b/gi, (code) => t(names[code.toLowerCase()]))
    .replace(/\bP2[′']/g, t("p2pLabel"))
    .replace(/\bbaseline B\b/gi, t("baseline"))
    .replace(/\bP(\d+)\b/g, (_, number) => slideLabel(Number(number)));
}
function error(e) {
  $("bannerText").textContent = customerMessage(e.message);
  $("banner").hidden = false;
}
function reason(value) {
  if (value === null) return "";
  const key = value.split(":")[0];
  return key in strings[S.lang] ? t(key) + (value.includes(":") ? value.slice(value.indexOf(":")) : "") : value;
}
function slideLabel(value) {
  const number = typeof value === "number" ? value : Number(value.replace(/^P/, ""));
  if (!Number.isInteger(number) || number < 1) throw Error("Invalid slide number");
  return t("slide").replace("{number}", number);
}
// Historical records may lack the label: find the ladder row by steps and options.
function referenceLabel(reference) {
  const row = catalog.report_references.find((row) => row.steps === reference.steps &&
    Object.keys(row.options).every((key) => row.options[key] === reference.options[key]));
  return t(row.label);
}
function availabilityReason(value) {
  if (value.reason === "veda_capacity")
    return t(value.reason).replace("{limit}", value.limit.toLocaleString("en-US"))
      .replace("{count}", value.blocks.toLocaleString("en-US"));
  return reason(value.reason);
}
function fmt(value) {
  if (value == null) return t("notMeasured");
  const v = Number(value);
  const [open, close] = S.lang === "zh" ? ["（", "）"] : [" (", ")"];
  return v >= 120
    ? `${v.toFixed(1)} ${t("seconds")}${open}${(v / 60).toFixed(1)} ${t("minutes")}${close}`
    : `${v.toFixed(2)} ${t("seconds")}`;
}
function referenceText(reference) {
  return `${t("report")}: ${referenceLabel(reference)} · ${fmt(reference.seconds)} · ${slideLabel(reference.source_slide)}`;
}
function stageName(name) {
  const labels = {
    MiniMaxH3PartitionAdmissionStage: "partitionStage",
    MiniMaxH3TextEncodingStage: "textStage",
    MiniMaxH3VisualEncodingStage: "visualStage",
    MiniMaxH3AudioEncodingStage: "audioStage",
    MiniMaxH3LatentPreparationStage: "latentStage",
    MiniMaxH3TimestepPreparationStage: "timestepStage",
    MiniMaxH3DenoisingStage: "denoiseStage",
    MiniMaxH3DecodingStage: "decodeStage",
  };
  return labels[name] ? t(labels[name]) : name;
}
function materialLabel(parts) {
  return parts.map((x) => (x === "first_frame" ? t("first") : x === "last_frame" ? t("last") : x)).join(" + ");
}
function typeName(type) {
  return t(type === "video_audio" ? "videoAudio" : type);
}
// Named tiers of the presentation ladder for the option sets it measured.
function tierKey(o) {
  const on = Object.keys(catalog.options).filter((k) => o[k]).join(",");
  return {
    "": "fourDense",
    tp2: "pairDense",
    veda: "fourVeda",
    "tp2,veda": "vedaBaseline",
    "tp2,veda,p2p": "tierCopy",
    "tp2,veda,p2p,p2o": "tierOutput",
    "tp2,veda,p2p,p2o,p2q": "tierAll",
  }[on];
}
function configChips(o, predictor) {
  const box = el("div", undefined, "chips");
  const tier = tierKey(o);
  if (tier) {
    const chip = el("span", t(tier), "chip tier");
    chip.style.setProperty("--role", configColour(o));
    box.append(chip);
  } else {
    for (const [key, item] of Object.entries(catalog.options)) {
      if (!o[key]) continue;
      const chip = el("span", t(item.label), "chip");
      chip.style.setProperty("--role", roleColour(item.colour_role));
      box.append(chip);
    }
  }
  if (o.veda) box.append(el("span", t(predictor === "r2va" ? "predR2va" : "predGeneral"), "chip"));
  return box;
}
function badge(state) {
  return el("span", t(state), "badge " + state);
}

// ---- Offline archive: the same views, served from embedded records and relative media files ----
function archiveFetch(path) {
  const reply = (status, body) => Promise.resolve({
    ok: status === 200, status, text: async () => JSON.stringify(body), json: async () => body,
  });
  if (path === "/api/config") return reply(200, ARCHIVE.catalog);
  if (path === "/api/status")
    return reply(200, { server: { state: "stopped", config: null, id: null, current_job: null }, queue: [], queue_length: 0 });
  if (path === "/api/jobs") return reply(200, { jobs: ARCHIVE.jobs });
  const match = path.match(/^\/api\/jobs\/([a-f0-9]{32})$/);
  const job = match && ARCHIVE.jobs.find((j) => j.id === match[1]);
  if (job) return reply(200, { ...job, queue_position: null });
  return reply(404, { error: t("archiveReadOnly") });
}
function videoUrl(job) {
  return ARCHIVE ? `media/${job.id}/output.mp4` : `/api/jobs/${encodeURIComponent(job.id)}/video`;
}
function inputUrl(job, index) {
  return ARCHIVE ? `media/${job.id}/inputs/${ARCHIVE.inputs[job.id][index]}`
    : `/api/jobs/${encodeURIComponent(job.id)}/inputs/${index}`;
}

// ---- Charts: single-series bars, a table view for each chart ----
function chartFrame(title, note, table) {
  const box = el("div", undefined, "chart");
  const head = el("div", undefined, "charthead");
  head.append(el("strong", title));
  const toggle = el("button", t("table"), "ghost small");
  toggle.type = "button";
  head.append(toggle);
  box.append(head);
  if (note) box.append(el("p", note, "note"));
  const plot = el("div");
  table.hidden = true;
  toggle.onclick = () => {
    table.hidden = !table.hidden;
    plot.hidden = !table.hidden;
    toggle.textContent = table.hidden ? t("table") : t("chart");
  };
  box.append(plot, table);
  return { box, plot };
}
function dataTable(columns, rows) {
  const table = el("table", undefined, "data");
  const head = el("tr");
  for (const [label, numeric] of columns) head.append(el("th", label, numeric ? "num" : ""));
  table.append(head);
  for (const row of rows) {
    const tr = el("tr");
    row.forEach((cell, i) => tr.append(el("td", cell, columns[i][1] ? "num" : "")));
    table.append(tr);
  }
  return table;
}
// Horizontal bars: rows {label, value, colour, extra}.
function barChart(title, rows, { note, extraColumn } = {}) {
  const columns = [[title, false], [t("seconds"), true]];
  if (extraColumn) columns.push([extraColumn, true]);
  const table = dataTable(columns, rows.map((r) => [r.label, fmt(r.value), ...(extraColumn ? [r.extra] : [])]));
  const { box, plot } = chartFrame(title, note, table);
  const max = Math.max(...rows.map((r) => r.value), 1e-9);
  const labelWidth = 190, valueWidth = 130, width = 760, barHeight = 22, gap = 8;
  const height = rows.length * (barHeight + gap);
  const graph = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title });
  rows.forEach((row, i) => {
    const y = i * (barHeight + gap);
    const w = Math.max(2, (row.value / max) * (width - labelWidth - valueWidth));
    graph.append(svg("text", { x: labelWidth - 10, y: y + barHeight / 2 + 4, "text-anchor": "end" }, row.label));
    const bar = svg("rect", { class: "bar", x: labelWidth, y, width: w, height: barHeight, rx: 4, fill: row.colour || "var(--accent)" });
    bar.append(svg("title", {}, `${row.label}: ${fmt(row.value)}${row.extra ? " · " + row.extra : ""}`));
    graph.append(bar);
    graph.append(svg("text", { class: "value", x: labelWidth + w + 8, y: y + barHeight / 2 + 4 },
      shortSeconds(row.value) + (row.extra ? ` · ${row.extra}` : "")));
  });
  plot.append(graph);
  return box;
}
// Vertical bars for per-step times with the mean and an optional report reference.
function stepChart(title, steps, { reference, total } = {}) {
  const table = dataTable([[t("stepLabel"), false], [t("seconds"), true]],
    steps.map((s) => [String(s.step + 1), fmt(s.seconds)]));
  const { box, plot } = chartFrame(title, null, table);
  const count = Math.max(total || 0, steps.length, 1);
  const values = steps.map((s) => s.seconds);
  const top = Math.max(...values, reference ? reference.value : 0, 1e-9) * 1.12;
  const width = 760, height = 210, left = 44, bottom = 26, right = 8, topPad = 8;
  const plotW = width - left - right, plotH = height - bottom - topPad;
  const graph = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title });
  const y = (v) => topPad + plotH - (v / top) * plotH;
  for (let i = 0; i <= 4; i++) {
    const v = (top / 4) * i;
    graph.append(svg("line", { class: "gridline", x1: left, x2: width - right, y1: y(v), y2: y(v) }));
    graph.append(svg("text", { x: left - 6, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(v < 10 ? 1 : 0)));
  }
  graph.append(svg("line", { class: "axisline", x1: left, x2: width - right, y1: y(0), y2: y(0) }));
  const slot = plotW / count, barW = Math.max(1, slot - 2);
  steps.forEach((s) => {
    const x = left + s.step * slot + 1;
    const bar = svg("rect", { class: "bar", x, y: y(s.seconds), width: barW, height: Math.max(1, y(0) - y(s.seconds)), rx: Math.min(4, barW / 2), fill: "var(--accent)" });
    bar.append(svg("title", {}, `${t("stepLabel")} ${s.step + 1}: ${fmt(s.seconds)}`));
    graph.append(bar);
  });
  for (const tick of new Set([1, Math.ceil(count / 2), count]))
    graph.append(svg("text", { x: left + (tick - 0.5) * slot, y: height - 8, "text-anchor": "middle" }, String(tick)));
  if (values.length) {
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    graph.append(svg("line", { class: "meanline", x1: left, x2: width - right, y1: y(mean), y2: y(mean) }));
    graph.append(svg("text", { class: "value", x: width - right, y: y(mean) - 5, "text-anchor": "end" },
      `${t("mean")} ${mean.toFixed(2)} ${t("perStep")}`));
  }
  if (reference) {
    graph.append(svg("line", { x1: left, x2: width - right, y1: y(reference.value), y2: y(reference.value), stroke: "var(--orange)", "stroke-dasharray": "2 3" }));
    graph.append(svg("text", { x: left + 6, y: y(reference.value) - 5 }, `${reference.label} ${reference.value.toFixed(2)} ${t("perStep")}`));
  }
  plot.append(graph);
  return box;
}

// ---- Header: navigation, server status, language, theme ----
function renderHeader() {
  document.documentElement.lang = S.lang === "zh" ? "zh-CN" : "en";
  document.querySelectorAll("[data-i]").forEach((node) => (node.textContent = t(node.dataset.i)));
  $("language").textContent = t("switchLanguage");
  const visible = S.jobs.filter((j) => !j.system);
  const running = visible.filter((j) => ACTIVE.includes(j.state)).length;
  $("jobCount").textContent = running ? `${running} ${t("filterActive")}` : String(visible.length);
  const box = $("server");
  box.replaceChildren();
  if (ARCHIVE) {
    box.append(el("span", undefined, "dot"), el("span", `${t("archiveMode")} · ${tf("archiveRecords", { n: visible.length })}`));
    return;
  }
  if (!S.status) return;
  const server = S.status.server;
  const busy = server.current_job !== null;
  const dot = el("span", undefined, "dot " + (busy ? "busy" : server.state === "ready" ? "ready"
    : ["loading", "launching", "stopping"].includes(server.state) ? "loading" : "bad"));
  box.append(dot, el("span", busy ? t("serverBusy") : t(server.state)));
  if (server.config) {
    const o = server.config.options;
    const tier = tierKey(o);
    box.append(el("span", "· " + (tier ? t(tier) : Object.keys(o).filter((k) => o[k]).map((k) => t(catalog.options[k].label)).join(" + "))
      + (o.veda ? " · " + t(server.config.predictor === "r2va" ? "predR2va" : "predGeneral") : "")
      + ` · ${server.config.steps} ${t("stepUnit")}`));
  }
  box.append(el("span", "· " + tf("queueLength", { n: S.status.queue_length })));
}

// ---- Create view ----
function draft() {
  const seed = $("seed").value.trim();
  if (!/^[0-9]+$/.test(seed) || BigInt(seed) > 9223372036854775807n) throw Error(t("specInvalid"));
  return {
    task: S.task,
    prompt: $("prompt").value,
    conditions: S.conditions.map((x) => x.condition),
    target: {
      duration_seconds: Number($("duration").value),
      aspect_ratio: $("aspect").value,
      short_edge: Number($("edge").value),
    },
    num_inference_steps: Number($("steps").value),
    seed,
    quality: "lossless",
    options: { ...S.options },
    predictor: S.task === "ref2va" ? $("predictor").value : "general",
  };
}
function setSpec(spec) {
  $("duration").value = spec.target.duration_seconds;
  $("aspect").value = spec.target.aspect_ratio;
  $("edge").value = spec.target.short_edge;
  $("steps").value = spec.num_inference_steps;
  $("seed").value = String(spec.seed);
}
function changeOption(key, value) {
  S.options[key] = value;
  if (value) for (const dep of catalog.dependencies[key]) changeOption(dep, true);
  else for (const child of Object.keys(S.options))
    if (catalog.dependencies[child].includes(key)) changeOption(child, false);
}
function renderTasks() {
  const box = $("tasks");
  box.replaceChildren();
  for (const name of ["t2va", "fl2va", "ref2va"]) {
    const button = el("button", t(name), name === S.task ? "active" : "");
    button.type = "button";
    button.setAttribute("role", "tab");
    button.setAttribute("aria-selected", String(name === S.task));
    button.disabled = !catalog.tasks[name].available;
    if (button.disabled) button.title = reason(catalog.tasks[name].reason);
    button.onclick = invoke(async () => {
      if (name === S.task) return;
      S.task = name;
      await loadPreset();
    });
    box.append(button);
  }
}
function renderRoleOptions() {
  const roles = S.task === "fl2va" ? ["first", "last"] : ["reference", "first", "last"];
  const role = $("role");
  const previous = role.value;
  role.replaceChildren(...roles.map((r) => Object.assign(el("option", t(r)), { value: r })));
  if (roles.includes(previous)) role.value = previous;
  const types = role.value === "reference" ? ["image", "video", "video_audio", "audio"] : ["image"];
  const type = $("mediaType");
  const previousType = type.value;
  type.replaceChildren(...types.map((x) => Object.assign(el("option", typeName(x)), { value: x })));
  if (types.includes(previousType)) type.value = previousType;
}
function renderMaterials() {
  $("materialsBox").hidden = S.task === "t2va";
  renderRoleOptions();
  const list = $("materialList");
  list.replaceChildren();
  S.conditions.forEach((item, index) => {
    const li = el("li", undefined, "material");
    const type = item.condition.type;
    let thumb;
    if (item.preview && type === "image") {
      thumb = el("img", undefined, "thumb");
      thumb.src = item.preview;
      thumb.alt = "";
    } else if (item.preview && type !== "audio") {
      thumb = el("video", undefined, "thumb");
      thumb.src = item.preview;
      thumb.muted = true;
      thumb.preload = "metadata";
    } else thumb = el("div", typeName(type), "thumb");
    const info = el("div");
    const parts = lastPlan && index < lastPlan.labels.length ? lastPlan.labels[index] : null;
    info.append(el("div", parts ? materialLabel(parts) : t("preview"), "tag"));
    const role = item.condition.role === "keyframe" ? (item.condition.frame_index === 0 ? t("first") : t("last")) : t("reference");
    info.append(el("small", `${role} · ${typeName(type)}${item.condition.preset_id ? " · " + t("preview") : ""}`, "muted"));
    const remove = el("button", t("remove"), "ghost small");
    remove.type = "button";
    remove.onclick = invoke(async () => {
      S.conditions.splice(index, 1);
      await updatePlan();
    });
    li.append(thumb, info, remove);
    list.append(li);
  });
}
function renderOptions() {
  const box = $("options");
  box.replaceChildren();
  for (const [key, item] of Object.entries(catalog.options)) {
    const availability = lastPlan ? lastPlan.availability[key] : { available: true, reason: null };
    const row = el("div", "", "option" + (S.options[key] ? " on" : "") + (availability.available ? "" : " disabled"));
    row.style.setProperty("--role", roleColour(item.colour_role));
    const toggle = el("label", undefined, "switch");
    const input = el("input");
    input.type = "checkbox";
    input.id = "opt-" + key;
    input.setAttribute("role", "switch");
    input.checked = S.options[key];
    input.disabled = !availability.available;
    input.onchange = invoke(async () => {
      changeOption(key, input.checked);
      await updatePlan();
    });
    toggle.append(input, el("span"));
    const text = el("div");
    const name = el("label", undefined, "name");
    name.htmlFor = input.id;
    name.append(el("i", undefined, "swatch"), document.createTextNode(t(item.label)));
    text.append(name, el("p", t(item.description)));
    const deps = catalog.dependencies[key];
    if (deps.length) text.append(el("p", `${t("depends")}: ${deps.map((d) => t(catalog.options[d].label)).join(" + ")}`));
    if (!availability.available) text.append(el("p", availabilityReason(availability), "note"));
    else if (key === "p2q" && availability.evidence)
      text.append(el("p", t({ offline: "qkvOffline", runtime: "qkvRuntime" }[availability.evidence]), "evidence"));
    row.append(toggle, text);
    box.append(row);
  }
  $("predictorField").hidden = !(S.task === "ref2va" && S.options.veda);
}
function renderSpecSummary() {
  $("specSummary").textContent =
    `${$("duration").value} ${t("seconds")} · ${$("aspect").value} · ${$("edge").value}p · ${$("steps").value} ${t("stepUnit")} · seed ${$("seed").value}`;
}
function renderPlan() {
  const box = $("planBox");
  box.replaceChildren();
  renderSpecSummary();
  if (S.planBusy) box.append(el("div", t("checking")));
  if (S.planError) {
    box.append(el("div", customerMessage(S.planError), "bad"));
    $("generate").disabled = true;
    return;
  }
  const p = lastPlan;
  if (!p) {
    $("generate").disabled = true;
    return;
  }
  $("tokenCount").textContent = `${t("tokens")}: ${p.geometry.text_rows === null ? t("unknown") : p.geometry.text_rows.toLocaleString("en-US")}`;
  const g = p.geometry;
  box.append(el("div", `${g.width} × ${g.height} · ${g.frames} ${t("frameUnit")} · ${p.restart_needed ? t("restart") : t("reuse")} · ${tf("queueLength", { n: p.queue_length })}`));
  if (p.reference) box.append(el("div", referenceText(p.reference), "ref"));
  for (const warning of p.warnings) box.append(el("div", reason(warning), "warn"));
  if (!p.task_availability.available) box.append(el("div", `${t("planBlocked")}: ${reason(p.task_availability.reason)}`, "bad"));
  $("generate").disabled = !p.task_availability.available || S.planBusy;
}
function renderCreate() {
  renderTasks();
  renderMaterials();
  renderOptions();
  renderPlan();
  renderCurrent();
}
async function updatePlan() {
  const revision = ++S.planRevision;
  S.planBusy = true;
  S.planError = null;
  renderPlan();
  let plan;
  try {
    plan = await api("/api/plan", "POST", draft());
  } catch (e) {
    if (revision !== S.planRevision) return;
    // Shown in the plan box: the form stays editable and Generate stays disabled.
    S.planBusy = false;
    lastPlan = null;
    S.planError = e.message;
    renderCreate();
    return;
  }
  if (revision !== S.planRevision) return;
  S.planBusy = false;
  lastPlan = plan;
  S.options = { ...plan.draft.options };
  renderCreate();
}
async function loadPreset() {
  const preset = catalog.presets[S.task];
  $("prompt").value = preset.prompt;
  setSpec(preset);
  S.conditions = preset.conditions.map((c, index) => {
    const condition = { ...c, preset_id: S.task, index };
    delete condition.uri;
    return { condition, preview: null };
  });
  if (S.task !== "ref2va") $("predictor").value = "general";
  await updatePlan();
}
async function uploadFile(file, type, roleValue) {
  const response = await fetch("/api/uploads", {
    method: "POST",
    headers: { "X-Requested-With": "h3demo", "X-Filename": encodeURIComponent(file.name || "material"), "Content-Type": file.type },
    body: file,
  });
  const record = await response.json();
  if (!response.ok) throw Error(record.error);
  const condition = { upload_id: record.id, type, role: roleValue === "reference" ? "reference" : "keyframe" };
  if (roleValue !== "reference") condition.frame_index = roleValue === "first" ? 0 : -1;
  return { condition, preview: URL.createObjectURL(file) };
}
async function submit(event) {
  event.preventDefault();
  $("generate").disabled = true;
  $("generate").textContent = t("submitting");
  try {
    await updatePlan();
    if (!lastPlan || !lastPlan.task_availability.available) return;
    const result = await api("/api/jobs", "POST", draft());
    S.activeId = result.id;
    localStorage.setItem("h3demo.active", result.id);
    S.activeJob = await api("/api/jobs/" + result.id);
    S.renderedCurrent = null;
    renderCurrent();
    await refreshJobs();
  } finally {
    $("generate").textContent = t("generate");
    renderPlan();
  }
}

// ---- Current job panel (the job this browser submitted) ----
function timeline(job) {
  const order = ["queued", "preparing_server", "running", "finalizing", "completed"];
  const at = order.indexOf(TERMINAL.includes(job.state) ? "completed" : job.state);
  const box = el("div", undefined, "timeline");
  order.forEach((state, i) => box.append(el("div", t(state), i < at ? "done" : i === at ? "now" : "")));
  return box;
}
function progressBlock(job) {
  const box = el("div");
  box.append(timeline(job));
  const total = job.plan.draft.num_inference_steps;
  const done = job.progress ? job.progress.steps.length : 0;
  const parts = [`${t("stepsDone")} ${done} / ${total}`];
  if (job.progress && job.progress.stage) parts.push(`${t("currentStage")}: ${stageName(job.progress.stage)}`);
  if (job.progress && job.progress.eta_s != null) parts.push(`${t("eta")} ${shortSeconds(job.progress.eta_s)}`);
  const started = job.running_unix || job.preparing_unix || job.created_unix;
  parts.push(`${t("elapsed")} ${shortSeconds(Date.now() / 1000 - started)}`);
  if (job.queue_position != null) parts.push(`${t("queue")} ${job.queue_position}`);
  const bar = el("div", undefined, "progressbar");
  const fill = el("span");
  fill.style.width = `${Math.round((100 * done) / total)}%`;
  bar.append(fill);
  box.append(bar, el("div", parts.join(" · "), "note"));
  if (job.progress && job.progress.steps.length)
    box.append(stepChart(t("stepsTitle"), job.progress.steps, { total }));
  return box;
}
function metricTiles(job) {
  const s = job.summary;
  const denoise = s.stages.find((x) => x.stage === "MiniMaxH3DenoisingStage");
  const tiles = el("div", undefined, "metrics");
  const add = (label, value, note) => {
    const tile = el("div", undefined, "metric");
    tile.append(el("span", label), el("strong", shortSeconds(value)));
    if (note) tile.append(el("small", note));
    tiles.append(tile);
  };
  add(t("request_latency_s"), s.request_latency_s, job.plan.reference ? `${t("report")} ${shortSeconds(job.plan.reference.seconds)}` : null);
  add(t("server_inference_s"), s.server_inference_s);
  add(t("denoiseStage"), denoise ? denoise.seconds : null, s.step_stats ? `${t("mean")} ${s.step_stats.mean.toFixed(2)} ${t("perStep")}` : null);
  add(t("queue_wait_s"), s.queue_wait_s);
  add(t("preparation_s"), s.preparation_s);
  return tiles;
}
function videoBlock(job) {
  const box = el("div");
  const video = el("video", undefined, "output");
  video.controls = true;
  video.playsInline = true;
  video.preload = "metadata";
  video.src = videoUrl(job);
  box.append(video);
  if (job.cold) box.append(el("p", t("cold"), "note"));
  return box;
}
function renderCurrent() {
  const box = $("current");
  const job = S.activeJob;
  if (!job) {
    if (S.renderedCurrent !== "empty") box.replaceChildren(el("p", t("currentEmpty"), "empty"));
    S.renderedCurrent = "empty";
    return;
  }
  // A finished job is rendered once so its video keeps playing across polls.
  const key = `${job.id}:${job.state}:${S.lang}`;
  if (TERMINAL.includes(job.state) && S.renderedCurrent === key) return;
  S.renderedCurrent = key;
  box.replaceChildren();
  const head = el("div", undefined, "jobhead");
  head.append(badge(job.state), el("strong", t(job.plan.draft.task)), configChips(job.plan.draft.options, job.plan.draft.predictor),
    el("span", job.id.slice(0, 8), "id"));
  box.append(head);
  if (ACTIVE.includes(job.state)) {
    box.append(progressBlock(job));
    const actions = el("div", undefined, "actions");
    const cancel = el("button", t("cancel"), "danger");
    cancel.type = "button";
    cancel.onclick = invoke(async () => {
      S.activeJob = await api("/api/jobs/" + job.id, "DELETE");
      renderCurrent();
      await refreshJobs();
    });
    actions.append(cancel);
    box.append(actions);
  } else if (job.state === "completed" && job.summary) {
    box.append(videoBlock(job), metricTiles(job));
  } else if (job.error) {
    box.append(el("p", customerMessage(job.error), "errortext"));
  }
  const actions = el("div", undefined, "actions");
  const detail = el("a", t("viewDetail"));
  detail.href = "#/jobs/" + job.id;
  actions.append(detail);
  box.append(actions);
}

// ---- Jobs view ----
function visibleJobs() {
  return S.jobs.filter((j) => (S.showSystem || !j.system) &&
    (S.filter === "all" || (S.filter === "active" ? ACTIVE.includes(j.state) : j.state === S.filter)));
}
function jobDuration(job) {
  if (job.state === "completed" && job.summary) return shortSeconds(job.summary.request_latency_s);
  if (ACTIVE.includes(job.state)) return shortSeconds(Date.now() / 1000 - (job.running_unix || job.created_unix));
  return "—";
}
function firstLine(text) {
  // Skip bare section headers such as "subject_definitions:" so the list shows content.
  const line = text.split("\n").find((x) => x.trim() && !/^[a-z_]+:$/.test(x.trim())) || "";
  return line.length > 140 ? line.slice(0, 140) + "…" : line;
}
// Same work: task, prompt, target, steps, seed and material content (SHA-256, type, role, frame).
function sameWork(job, anchor = lastPlan) {
  if (anchor === null) return false;
  const d = job.plan.draft, current = anchor.draft;
  return (
    d.num_inference_steps === current.num_inference_steps &&
    String(d.seed) === String(current.seed) &&
    d.conditions.length === current.conditions.length &&
    d.conditions.every((c, i) => {
      const other = current.conditions[i];
      return c.sha256 !== undefined && c.sha256 === other.sha256 &&
        c.type === other.type && c.role === other.role && c.frame_index === other.frame_index;
    }) &&
    d.task === current.task &&
    d.prompt === current.prompt &&
    Object.keys(d.target).length === Object.keys(current.target).length &&
    Object.keys(d.target).every((k) => d.target[k] === current.target[k])
  );
}
function renderHistory() {
  const filters = $("filters");
  filters.replaceChildren();
  for (const [key, label] of [["all", "filterAll"], ["active", "filterActive"], ["completed", "completed"], ["failed", "failed"], ["cancelled", "cancelled"]]) {
    const button = el("button", t(label), S.filter === key ? "active" : "");
    button.type = "button";
    button.onclick = () => { S.filter = key; renderHistory(); };
    filters.append(button);
  }
  $("showSystem").checked = S.showSystem;
  const rows = $("jobRows");
  rows.replaceChildren();
  const jobs = visibleJobs();
  for (const job of jobs) {
    const tr = el("tr", undefined, "row" + (job.system ? " system" : ""));
    const pick = el("td");
    const check = el("input");
    check.type = "checkbox";
    check.setAttribute("aria-label", t("select"));
    check.disabled = !TERMINAL.includes(job.state);
    check.checked = S.selected.has(job.id);
    check.onclick = (event) => event.stopPropagation();
    check.onchange = () => {
      if (check.checked) S.selected.add(job.id);
      else S.selected.delete(job.id);
      renderSelection();
    };
    pick.append(check);
    const d = job.plan.draft;
    const config = el("td");
    config.append(job.system ? el("span", t("systemRecord"), "muted") : configChips(d.options, d.predictor));
    const status = el("td");
    status.append(badge(job.state));
    tr.append(pick, el("td", clock(job.created_unix), "time"), el("td", t(d.task)), el("td", firstLine(d.prompt), "prompt"),
      config, status, el("td", jobDuration(job), "num"));
    tr.onclick = () => { location.hash = "#/jobs/" + job.id; };
    rows.append(tr);
  }
  $("jobsEmpty").hidden = jobs.length > 0;
  $("jobsEmpty").textContent = S.jobs.some((j) => !j.system) ? t("noMatching") : t("noJobs");
  renderSelection();
}
function renderSelection() {
  // Drop selections whose records no longer exist (deleted elsewhere).
  for (const id of [...S.selected]) if (!S.jobs.some((j) => j.id === id)) S.selected.delete(id);
  const chosen = S.jobs.filter((j) => S.selected.has(j.id));
  const comparable = chosen.filter((j) => j.state === "completed" && j.summary);
  const compare = $("compareButton");
  compare.textContent = tf("compareSelected", { n: comparable.length });
  compare.disabled = comparable.length < 2;
  compare.onclick = () => { S.comparing = !S.comparing; renderSelection(); };
  const remove = $("deleteButton");
  remove.hidden = ARCHIVE !== null;
  remove.textContent = tf("deleteSelected", { n: chosen.length });
  remove.disabled = chosen.length === 0;
  remove.onclick = invoke(async () => {
    if (!confirm(tf("deleteConfirmMany", { n: chosen.length }))) return;
    for (const job of chosen) await deleteJob(job.id);
    await refreshJobs();
  });
  const panel = $("comparePanel");
  panel.hidden = !(S.comparing && comparable.length >= 2);
  if (panel.hidden) return;
  const slowest = Math.max(...comparable.map((j) => j.summary.request_latency_s));
  const rows = comparable
    .sort((a, b) => b.summary.request_latency_s - a.summary.request_latency_s)
    .map((j) => {
      const tier = tierKey(j.plan.draft.options);
      return {
        label: `${j.id.slice(0, 6)} · ${tier ? t(tier) : t(j.plan.draft.task)}`,
        value: j.summary.request_latency_s,
        colour: configColour(j.plan.draft.options),
        extra: `${(slowest / j.summary.request_latency_s).toFixed(2)}×`,
      };
    });
  panel.replaceChildren(barChart(t("compareTitle"), rows, { note: t("comparisonNote"), extraColumn: t("vsSlowest") }));
  const legend = el("div", undefined, "legend");
  for (const [colour, key] of [["grey", "fourDense"], ["blue", "tp2Label"], ["orange", "vedaLabel"], ["aqua", "lossless"]]) {
    const item = el("span");
    const swatch = el("i");
    swatch.style.setProperty("--role", `var(--${colour})`);
    item.append(swatch, document.createTextNode(t(key)));
    legend.append(item);
  }
  panel.append(legend);
}
async function refreshJobs() {
  S.jobs = (await api("/api/jobs")).jobs;
  renderHeader();
  if (route().view === "jobs") renderHistory();
}
// Soft delete on the server: the record leaves every list; an administrator can restore it.
async function deleteJob(id) {
  // No request body: the route reads none, and unread bytes would corrupt the next keep-alive request.
  await api(`/api/jobs/${id}/delete`, "POST");
  S.selected.delete(id);
  if (S.activeId === id) {
    S.activeId = null;
    S.activeJob = null;
    S.renderedCurrent = null;
    localStorage.removeItem("h3demo.active");
  }
  if (S.detail && S.detail.id === id) S.detail = null;
}

// ---- Detail view ----
function referenceFigures(job) {
  const box = el("div", undefined, "refs");
  job.plan.draft.conditions.forEach((condition, index) => {
    const figure = el("figure", undefined, "ref");
    const caption = tf("mediaRole", { label: materialLabel(job.plan.labels[index]), type: typeName(condition.type) });
    let media;
    if (condition.type === "image") {
      media = el("img");
      media.alt = caption;
    } else {
      media = el(condition.type === "audio" ? "audio" : "video");
      media.controls = true;
      media.preload = "metadata";
      media.setAttribute("aria-label", caption);
    }
    media.src = inputUrl(job, index);
    figure.append(media, el("figcaption", caption));
    box.append(figure);
  });
  return box;
}
function settingsCard(job) {
  const card = el("div", undefined, "card");
  card.append(el("h3", t("settings")));
  const d = job.plan.draft, g = job.plan.geometry, media = job.summary ? job.summary.media : null;
  const list = el("dl", undefined, "kv");
  const add = (key, value) => {
    list.append(el("dt", key));
    const dd = el("dd");
    if (value instanceof Node) dd.append(value);
    else dd.textContent = value;
    list.append(dd);
  };
  add(t("colTask"), t(d.task));
  const options = el("div", undefined, "chips");
  for (const [key, item] of Object.entries(catalog.options)) {
    const chip = el("span", `${t(item.label)}: ${t(d.options[key] ? "on" : "off")}`, "chip");
    chip.style.setProperty("--role", d.options[key] ? roleColour(item.colour_role) : "var(--line)");
    options.append(chip);
  }
  add(t("colConfig"), options);
  if (d.options.veda) add(t("predictor"), t(catalog.predictors[d.predictor].label));
  add(t("resolution"), media ? `${media.width} × ${media.height} · ${media.fps} ${t("fpsUnit")}` : `${g.width} × ${g.height} · ${g.fps} ${t("fpsUnit")}`);
  add(t("duration"), `${d.target.duration_seconds} · ${d.target.aspect_ratio} · ${g.frames} ${t("frameUnit")}`);
  add(t("steps"), String(d.num_inference_steps));
  add(t("seed"), String(d.seed));
  if (job.summary && job.summary.qkv_overlap_evidence)
    add(t("qkvEvidence"), t({ offline: "qkvOffline", runtime: "qkvRuntime" }[job.summary.qkv_overlap_evidence]));
  add(t("jobId"), job.id);
  add(t("created"), clock(job.created_unix));
  card.append(list);
  if (d.conditions.length) {
    card.append(el("h3", t("conditions")));
    card.append(referenceFigures(job));
  }
  card.append(el("h3", t("fullPrompt")));
  const prompt = el("div", d.prompt, "promptbox");
  card.append(prompt);
  if (d.prompt.length > 400 || d.prompt.split("\n").length > 8) {
    const toggle = el("button", t("expand"), "ghost small");
    toggle.type = "button";
    toggle.onclick = () => {
      prompt.classList.toggle("open");
      toggle.textContent = prompt.classList.contains("open") ? t("collapse") : t("expand");
    };
    card.append(toggle);
  } else prompt.classList.add("open");
  return card;
}
function perStepReference(job) {
  if (!job.plan.reference) return null;
  const key = { fourDense: "tp4_dense", pairDense: "tp2_dense", vedaBaseline: "p0", tierAll: "delivered" }[tierKey(job.plan.draft.options)];
  if (!key || !(key in catalog.per_step_references)) return null;
  return { value: catalog.per_step_references[key], label: `${t("referenceLine")} · ${t(catalog.per_step_reference_labels[key])}` };
}
function timingSection(job) {
  const box = el("div", undefined, "card section");
  box.append(el("h3", t("timing")));
  box.append(metricTiles(job));
  const s = job.summary;
  const total = s.stages.reduce((a, x) => a + x.seconds, 0);
  box.append(barChart(t("stageBreakdown"), s.stages.map((x) => ({
    label: stageName(x.stage),
    value: x.seconds,
    colour: x.stage === "MiniMaxH3DenoisingStage" ? "var(--accent)" : "var(--grey)",
    extra: total ? `${(100 * x.seconds / total).toFixed(1)}%` : "",
  })), { extraColumn: t("shareLabel") }));
  box.append(el("div", undefined, "section"));
  box.append(stepChart(t("stepsTitle"), s.steps, { reference: perStepReference(job), total: job.plan.draft.num_inference_steps }));
  if (s.step_stats)
    box.append(el("p", `${t("minimum")} ${s.step_stats.min.toFixed(2)} · ${t("mean")} ${s.step_stats.mean.toFixed(2)} · ${t("maximum")} ${s.step_stats.max.toFixed(2)} ${t("perStep")} · ${t("allRanks")}`, "note"));
  if (job.plan.reference) box.append(el("p", referenceText(job.plan.reference), "note"));
  if (job.phases.length) {
    box.append(el("h3", t("phasesTitle")));
    const list = el("div", undefined, "note");
    job.phases.forEach((phase, i) => {
      const end = i + 1 < job.phases.length ? job.phases[i + 1].unix : job.running_unix || job.finished_unix;
      list.append(el("div", `${t(phase.phase)} · ${end ? shortSeconds(Math.max(0, end - phase.unix)) : "—"}`));
    });
    box.append(list);
  }
  return box;
}
function renderDetail() {
  const view = $("viewDetail");
  const job = S.detail;
  if (!job) return;
  const key = `${job.id}:${job.state}:${S.lang}`;
  if (TERMINAL.includes(job.state) && S.renderedDetail === key) return;
  S.renderedDetail = key;
  view.replaceChildren();
  const back = el("a", t("backToJobs"));
  back.href = "#/jobs";
  const head = el("div", undefined, "detailhead");
  head.append(el("h2", t(job.plan.draft.task)), badge(job.state), configChips(job.plan.draft.options, job.plan.draft.predictor),
    el("span", undefined, "spacer"));
  if (job.state === "completed" && job.summary) {
    const compare = el("button", t("compareWork"));
    compare.type = "button";
    compare.onclick = () => {
      const runs = S.jobs.filter((j) => j.state === "completed" && j.summary && sameWork(j, job.plan));
      if (runs.length < 2) {
        error(Error(t("sameWorkNone")));
        return;
      }
      S.selected = new Set(runs.map((j) => j.id));
      S.comparing = true;
      S.filter = "all";
      location.hash = "#/jobs";
    };
    head.append(compare);
  }
  if (!job.system && !ARCHIVE) {
    const reuse = el("button", t("useSettings"));
    reuse.type = "button";
    reuse.onclick = invoke(() => reuseSettings(job));
    head.append(reuse);
  }
  if (ARCHIVE) {
    // Read-only archive: no cancel or delete.
  } else if (ACTIVE.includes(job.state)) {
    const cancel = el("button", t("cancel"), "danger");
    cancel.type = "button";
    cancel.onclick = invoke(async () => {
      S.detail = await api("/api/jobs/" + job.id, "DELETE");
      renderDetail();
      await refreshJobs();
    });
    head.append(cancel);
  } else {
    const remove = el("button", t("deleteRecord"), "danger");
    remove.type = "button";
    remove.onclick = invoke(async () => {
      if (!confirm(t("deleteConfirm"))) return;
      await deleteJob(job.id);
      location.hash = "#/jobs";
      await refreshJobs();
    });
    head.append(remove);
  }
  view.append(back, head);
  const grid = el("div", undefined, "detailgrid");
  const main = el("div");
  const mediaCard = el("div", undefined, "card");
  if (job.state === "completed" && job.summary) mediaCard.append(videoBlock(job));
  else if (ACTIVE.includes(job.state)) mediaCard.append(progressBlock(job));
  else mediaCard.append(el("p", job.error ? customerMessage(job.error) : t(job.state), job.error ? "errortext" : "empty"));
  main.append(mediaCard);
  if (job.state === "completed" && job.summary) main.append(timingSection(job));
  grid.append(main, settingsCard(job));
  view.append(grid);
}
async function reuseSettings(job) {
  const d = job.plan.draft;
  const conditions = [];
  for (const [index, condition] of d.conditions.entries()) {
    const response = await fetch(`/api/jobs/${encodeURIComponent(job.id)}/inputs/${index}`);
    if (!response.ok) throw Error((await response.json()).error);
    const blob = await response.blob();
    const role = condition.role === "reference" ? "reference" : condition.frame_index === 0 ? "first" : "last";
    conditions.push(await uploadFile(new File([blob], `input-${index}`, { type: blob.type }), condition.type, role));
  }
  S.task = d.task;
  $("prompt").value = d.prompt;
  setSpec(d);
  S.options = { ...d.options };
  $("predictor").value = d.predictor;
  S.conditions = conditions;
  location.hash = "#/create";
  await updatePlan();
}

// ---- Routing and polling ----
function route() {
  const hash = location.hash || "#/create";
  const match = hash.match(/^#\/jobs\/([a-f0-9]{32})$/);
  if (match) return { view: "detail", id: match[1] };
  return { view: hash === "#/jobs" ? "jobs" : "create" };
}
async function renderRoute() {
  if (ARCHIVE && route().view === "create") {
    location.replace("#/jobs");
    return;
  }
  const r = route();
  $("viewCreate").hidden = r.view !== "create";
  $("viewJobs").hidden = r.view !== "jobs";
  $("viewDetail").hidden = r.view !== "detail";
  $("navCreate").classList.toggle("active", r.view === "create");
  $("navJobs").classList.toggle("active", r.view !== "create");
  if (r.view === "jobs") renderHistory();
  if (r.view === "create") renderCreate();
  if (r.view === "detail") {
    if (!S.detail || S.detail.id !== r.id) {
      S.detail = await api("/api/jobs/" + r.id);
      S.renderedDetail = null;
    }
    renderDetail();
  }
  window.scrollTo(0, 0);
}
let tickCount = 0;
async function tick() {
  if (polling) return;
  polling = true;
  try {
    tickCount++;
    const r = route();
    if (S.activeId && (!S.activeJob || !TERMINAL.includes(S.activeJob.state))) {
      const before = S.activeJob ? S.activeJob.state : null;
      S.activeJob = await api("/api/jobs/" + S.activeId);
      if (r.view === "create") renderCurrent();
      if (TERMINAL.includes(S.activeJob.state) && before !== S.activeJob.state) await refreshJobs();
    }
    if (r.view === "detail" && S.detail && !TERMINAL.includes(S.detail.state)) {
      S.detail = await api("/api/jobs/" + S.detail.id);
      renderDetail();
    }
    if (tickCount % 3 === 0) {
      S.status = await api("/api/status");
      renderHeader();
    }
    if (tickCount % 6 === 0) await refreshJobs();
  } catch (e) {
    error(e);
  } finally {
    polling = false;
  }
}

async function start() {
  if (localStorage.getItem("h3demo.theme")) document.documentElement.dataset.theme = localStorage.getItem("h3demo.theme");
  if (ARCHIVE) {
    window.fetch = archiveFetch;
    S.activeId = null;
    $("navCreate").hidden = true;
  }
  catalog = await api("/api/config");
  S.options = { ...catalog.default_options };
  for (const value of catalog.spec_limits.aspects)
    $("aspect").append(Object.assign(el("option", value), { value }));
  for (const value of catalog.spec_limits.short_edge_suggestions)
    $("edges").append(Object.assign(el("option"), { value }));
  for (const [key, item] of Object.entries(catalog.predictors))
    $("predictor").append(Object.assign(el("option", t(item.label)), { value: key }));
  $("language").onclick = invoke(async () => {
    S.lang = S.lang === "zh" ? "en" : "zh";
    localStorage.setItem("h3demo.lang", S.lang);
    for (const [key, item] of Object.entries(catalog.predictors))
      $("predictor").querySelector(`option[value="${key}"]`).textContent = t(item.label);
    S.renderedCurrent = null;
    S.renderedDetail = null;
    renderHeader();
    await renderRoute();
  });
  $("theme").onclick = () => {
    const dark = document.documentElement.dataset.theme === "dark" ||
      (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
    document.documentElement.dataset.theme = dark ? "light" : "dark";
    localStorage.setItem("h3demo.theme", document.documentElement.dataset.theme);
  };
  $("bannerClose").onclick = () => { $("banner").hidden = true; };
  $("preset").onclick = invoke(loadPreset);
  $("reset").onclick = invoke(async () => {
    setSpec(catalog.presets[S.task]);
    await updatePlan();
  });
  for (const id of ["prompt", "duration", "aspect", "edge", "steps", "seed", "predictor"])
    $(id).onchange = invoke(updatePlan);
  $("role").onchange = () => renderRoleOptions();
  $("file").onchange = invoke(async () => {
    const file = $("file").files[0];
    if (!file) return;
    const label = $("file").previousElementSibling;
    label.textContent = t("uploading");
    try {
      S.conditions.push(await uploadFile(file, $("mediaType").value, $("role").value));
    } finally {
      label.textContent = t("addMaterial");
      $("file").value = "";
    }
    await updatePlan();
  });
  $("form").onsubmit = invoke(submit);
  $("showSystem").onchange = () => { S.showSystem = $("showSystem").checked; renderHistory(); };
  $("refresh").onclick = invoke(refreshJobs);
  window.addEventListener("hashchange", invoke(renderRoute));

  S.status = await api("/api/status");
  S.jobs = (await api("/api/jobs")).jobs;
  if (S.activeId && !S.jobs.some((j) => j.id === S.activeId)) {
    S.activeId = null;
    localStorage.removeItem("h3demo.active");
  }
  if (S.activeId) S.activeJob = await api("/api/jobs/" + S.activeId);
  renderHeader();
  $("prompt").value = catalog.presets.t2va.prompt;
  setSpec(catalog.presets.t2va);
  if (ARCHIVE) {
    if (route().view === "create") location.replace("#/jobs");
    await renderRoute();
    return; // Nothing to plan or poll offline.
  }
  await renderRoute();
  await updatePlan();
  setInterval(tick, 1500);
}
start().catch(error);
