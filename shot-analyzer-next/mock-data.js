(function exposeMockData(root) {
  const data = {
    report: {
      id: "mock-2026-10-11-01",
      status: "AVAILABLE_SINGLE",
      title: "球抬到胸口时，身体还在下沉",
      observation: "球已抬到胸口附近，身体仍在继续下沉。",
      possibleEffect: "球先举起又回落，可能让出手前多一次调整。可以试着连贯完成，再比较手感和进球表现。",
      cue: "先开始屈膝，再让球和身体一起连续向上。",
      evidenceFrames: [18, 23, 27, 31],
      metrics: [
        { label: "抬球开始", value: "第 19 帧", note: "篮球开始持续向上", highlight: false },
        { label: "身体最低点", value: "第 27 帧", note: "比抬球晚约 8 帧 · 约 267 ms", highlight: true },
        { label: "回放画面", value: "人和球都清楚", note: "可对照举球与下蹲", highlight: false }
      ],
      scope: {
        title: "当前机位适合看动作顺序",
        text: "画面接近侧面，身体和篮球在关键区间内可见。举球、下蹲和随挥能看清。细小肘角、实际的左右移动和手指发力还看不准。"
      },
      supporting: [
        { tone: "positive", label: "保持项", title: "随挥完整可见", detail: "离手后投篮臂继续向上保持到第 48 帧，本次不建议额外调整。", frame: 48 },
        { tone: "neutral", label: "补充观察", title: "出手前躯干位置稳定", detail: "出手前这段画面里，上身没有明显向后移。", frame: 35 }
      ],
      actionTimeline: [
        { phase: "准备", frame: 8, time: "0.27", note: "身体稳定，篮球位于腰部附近。" },
        { phase: "开始下沉", frame: 18, time: "0.60", note: "膝部开始屈曲，篮球仍处在准备位置。" },
        { phase: "抬球", frame: 23, time: "0.77", note: "篮球已经向胸口上移，身体仍继续下沉。" },
        { phase: "身体最低点", frame: 27, time: "0.90", note: "球已经举起来，身体还在向下。" },
        { phase: "确认离手", frame: 38, time: "1.27", note: "球在这几帧之间离开了投篮手。" },
        { phase: "随挥", frame: 48, time: "1.60", note: "投篮臂保持伸展，随挥完整可见。" },
        { phase: "落地", frame: 61, time: "2.03", note: "双脚回到画面内，本次落地可回看。" }
      ],
      flight: {
        status: "PARTIAL",
        label: "路线不完整",
        headline: "看到了离手后的前半段球路",
        description: "离手后直接看到篮球 9 帧，短暂补位 3 帧；篮球到达篮筐前离开画面，因此只用于回看，不计算球速、出手角或入筐角。",
        observed: 9,
        estimated: 3,
        missing: 5,
        requested: 22,
        points: [[84,251],[132,213],[183,178],[238,148],[298,124],[362,108],[429,100]],
        estimatedPoints: [[494,98],[558,104],[617,119]]
      },
      keyframes: [
        { phase: "准备", frame: 8, note: "球位于腰部附近" },
        { phase: "开始下沉", frame: 18, note: "膝部开始屈曲" },
        { phase: "身体最低点", frame: 27, note: "抬球已经发生" },
        { phase: "确认离手", frame: 38, note: "已看清这次投篮的球离开手" },
        { phase: "随挥", frame: 48, note: "投篮臂保持伸展" }
      ],
      quality: [
        { state: "pass", title: "人物完整入镜", detail: "关键动作区间内头、髋、膝和脚均可见。" },
        { state: "pass", title: "一直跟着同一位投篮者", detail: "这段画面里一直能认准投篮的人。" },
        { state: "pass", title: "离手事件已确认", detail: "连着看手和球的位置，球约在第 38 帧离手。" },
        { state: "partial", title: "篮球路线不完整", detail: "前半段球路能看清，球速和出手角度还算不准。" }
      ],
      pipeline: [
        { title: "读取视频", detail: "72 帧 · 30 fps · 1280 × 720", state: "done" },
        { title: "锁定投篮者", detail: "关键区间身份连续", state: "done" },
        { title: "定位动作事件", detail: "下沉、最低点、离手、随挥", state: "done" },
        { title: "查看篮球位置", detail: "9 帧看清篮球 · 路线不完整", state: "partial" },
        { title: "生成单球观察", detail: "说明看清的动作和下一球怎么试", state: "done" }
      ],
      videoInfo: [
        ["文件", "示例_中距离投篮.mp4"], ["时长", "2.40 秒"], ["帧率", "30 fps"],
        ["画面", "1280 × 720"], ["机位", "接近侧面"], ["分析版本", "single-shot mock v1"]
      ],
      technical: {
        releaseStatus: "CONFIRMED",
        releaseFrame: 38,
        shootingSide: "右手",
        poseFrames: 66,
        ballCandidateFrames: 19,
        directFlightFrames: 9,
        estimatedFrames: 3,
        missingFrames: 5,
        ruleVersion: "CHAIN-03/mock-1",
        evidenceGrade: "C",
        observationFrames: [
          { frame: 33, state: "candidate", label: "可能的篮球位置" },
          { frame: 35, state: "held", label: "持球移动" },
          { frame: 38, state: "release", label: "确认离手" },
          { frame: 40, state: "observed", label: "直接看到篮球" },
          { frame: 42, state: "observed", label: "直接看到篮球" },
          { frame: 44, state: "estimated", label: "短暂缺失补位" },
          { frame: 46, state: "observed", label: "直接看到篮球" },
          { frame: 49, state: "missing", label: "篮球未检出" }
        ]
      }
    },
    snapshots: [
      { frame: 18, time: "0.60", phase: "开始屈膝", note: "下肢开始下沉", ball: [346, 242], joints: [[320,126],[316,166],[286,188],[337,191],[272,242],[352,239],[305,236],[340,238],[294,302],[349,300],[285,367],[366,367]] },
      { frame: 23, time: "0.77", phase: "篮球上抬", note: "球已向上，身体仍在下沉", ball: [367, 200], joints: [[322,132],[319,172],[289,194],[343,193],[278,242],[365,213],[307,244],[344,245],[295,316],[355,312],[284,373],[372,369]] },
      { frame: 27, time: "0.90", phase: "身体最低点", note: "抬球与下沉方向相反", ball: [395, 166], joints: [[327,137],[323,178],[292,199],[351,196],[284,245],[391,177],[310,251],[350,251],[296,324],[362,319],[281,374],[380,370]] },
      { frame: 31, time: "1.03", phase: "共同向上", note: "球和身体开始同向上升", ball: [431, 128], joints: [[337,125],[331,168],[302,190],[360,184],[297,232],[421,143],[320,235],[357,234],[307,300],[367,296],[298,367],[382,365]] }
    ],
    records: [
      { date: "10 月 11 日", iso: "2026-10-11", distance: "中距离", title: "球抬到胸口时，身体还在下沉", detail: "单球观察 · 证据清晰", status: "可复查" },
      { date: "10 月 8 日", iso: "2026-10-08", distance: "中距离", title: "身体姿态可看，离手尚未确认", detail: "姿态观察 · 不评价球相关动作", status: "部分可看" },
      { date: "10 月 3 日", iso: "2026-10-03", distance: "三分", title: "人物在画面里太小", detail: "证据不足 · 建议重新拍摄", status: "需重拍" },
      { date: "9 月 28 日", iso: "2026-09-28", distance: "中距离", title: "这球的动作衔接比较连贯", detail: "积极表现 · 动作完整", status: "已完成" }
    ]
  };

  data.scenarios = {
    finding: { label: "有重点观察", plan: { available: true, status: "PILOT_FINDING", headline: data.report.title, primary: { detail: data.report.observation }, impact: data.report.possibleEffect, drill: data.report.cue }, scope: data.report.scope.text, available: "动作衔接、关键画面与部分篮球路线", withheld: "球速、出手角、入筐角及跨球稳定性" },
    maintain: { label: "未发现明确问题", plan: { available: true, status: "NO_SUPPORTED_ISSUE", headline: "这球的动作衔接比较连贯", primary: { detail: "看清的起身和举球能接上，中间没有明显停顿。" }, impact: "保持现在的节奏，再看看接下来几球是否同样连贯。", drill: "保持现在的出手节奏。" }, scope: "仅评价这次看得清的动作区间。", available: "本次动作观察", withheld: "长期稳定性、命中原因与未测得的物理量" },
    partial: { label: "部分证据可用", plan: { available: true, status: "PARTIAL_EVIDENCE", headline: "可以回看动作，暂不足以判断衔接", primary: { detail: "动作关键区间存在缺失，无法可靠比较上下肢的先后顺序。" }, impact: "关键动作还有缺失，先补全画面再判断。", drill: "下次保留准备到落地的完整过程，让身体和篮球持续留在画面内。" }, scope: "缺失区间不参与动作判断。", available: "已观测区间的回看", withheld: "不完整区间的时序结论与纠正动作建议" },
    pose: { label: "仅姿态可看", plan: { available: true, status: "POSE_ONLY", headline: "身体姿态可看，球何时离手还不确定", primary: { detail: "身体姿态仍可观察，但篮球身份或离手时刻没有得到确认。" }, impact: "可以描述身体姿态，不能据此分析动作与篮球的先后或球路。", drill: "让投篮手和篮球更清楚，完整拍到持球、离手和后续飞行。" }, scope: "篮球身份或离手未确认，不发布球相关判断。", available: "身体姿态观察", withheld: "确认离手、球与身体时序、球路、速度与角度" },
    context: { label: "机位限制", plan: { available: true, status: "CONTEXT_ONLY", headline: "从正面拍摄，有些动作被挡住", primary: { code: "front_view_context", detail: "当前人物正对镜头，不适合评价侧面动作顺序与身体前后倾斜。" }, impact: "正面拍摄容易让手臂和身体重叠，举球与起身的细节会被挡住。", drill: "想看清动作衔接，下次从投篮手一侧固定拍摄。" }, scope: "正面或背面机位、移动投篮需遵循各自的观察范围。", available: "当前机位可支持的观察", withheld: "侧面动作时序、细小关节角和前后倾斜" },
    retake: { label: "需要重拍", plan: { available: false, status: "WITHHELD", headline: "人物太小，这次不判断动作", primary: null, reviews: [{ detail: "人物在画面里占比过小，关键关节与篮球不足以可靠核对。" }], impact: "关节和手部看不清，暂时判断不了动作。", drill: "把手机移近，固定机位，让全身、投篮手和篮球清楚入镜后再拍一次。" }, scope: "本次不发布动作结论。", available: "原视频回看", withheld: "动作诊断、离手判断、球路与物理量" },
    error: { label: "分析失败", failure: true, plan: { available: false, headline: "分析没有完成，视频还在", reviews: [{ detail: "分析暂时出错，还没有生成动作建议。" }], impact: "分析服务暂时出错，稍后可用这段视频重试。", drill: "视频还在，稍后用这段视频重试即可。" }, scope: "服务失败时不发布分析结论。", available: "所选原视频与重试入口", withheld: "所有未完成的分析结果" }
  };
  data.records.forEach((record, index) => { record.scenario = ["finding", "pose", "retake", "maintain"][index]; });
  root.PShotMock = Object.freeze(data);
})(typeof globalThis !== "undefined" ? globalThis : window);
