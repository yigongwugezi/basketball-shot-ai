(function exposeUiModel(root, factory) {
  const catalog = typeof module !== "undefined" && module.exports
    ? require("./diagnostic-catalog.js")
    : root?.PShotDiagnosticCatalog;
  const api = factory(catalog);
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (root) root.BasketballUI = api;
})(typeof window !== "undefined" ? window : globalThis, (catalog) => {
  const reliabilityLabels = {
    HIGH: "可以使用",
    MEDIUM: "可以参考",
    UNQUALIFIED: "暂时不能测",
  };

  const displayFrame = (frameIndex) => Number.isFinite(frameIndex) ? Math.round(frameIndex) + 1 : "—";
  const poseContinuityReason = (continuity) => continuity?.basis === "ambiguous_shooter"
    ? "同一画面里几个人的动作接近，没能认准这次投篮的人"
    : continuity?.basis === "tracker_reacquired"
      ? "中间一段没跟住投篮者，重新看清后的位置还没能与前面接上"
      : continuity?.basis === "one_frame_pelvis_jump"
        ? "相邻两帧标出的身体中心相差超过一个身高"
        : "相邻画面里标出的身体位置和大小变化过大";

  // A time gap is not a leg-arm sequence when the measured leg motion is just pose jitter.
  const hasMeasuredKneeExtension = (action) =>
    Number.isFinite(action?.loading_to_release_motion?.knee_extension_deg)
    && action.loading_to_release_motion.knee_extension_deg >= 12;

  const failureRules = [
    { pattern: /size|scale|reciprocal|metric.profile|fit/i, title: "暂时不能准确计算球速和出手角度", advice: "画面缺少距离参照。下次拍进篮筐或已知尺寸的场地标线。" },
    { pattern: /view|camera|near.side|out.of.plane/i, title: "这个角度看不清投篮细节", advice: "下次从球员侧面或近侧面稳定拍摄，减少明显的纵深方向球路。" },
    { pattern: /epoch|separation|contact/i, title: "没有看清球在哪一帧离手", advice: "下次完整拍到持球、球离手和出手后的飞行过程。" },
    { pattern: /uncertainty|stability|unstable|disagreement|unqualified/i, title: "这次测量不够稳定", advice: "请固定手机，并让篮球在画面中更清楚、更连续。" },
    { pattern: /track|flight|temporal|support|observation|detection|missing/i, title: "没有连续看清篮球路线", advice: "下次至少拍到球离手后半秒左右的飞行过程，并尽量避免遮挡。" },
  ];

  function qualification(measurement) {
    if (measurement?.publishable === false || (measurement?.status && measurement.status !== "AVAILABLE")) return "UNQUALIFIED";
    const value = measurement?.release_state?.qualification;
    return value === "HIGH" || value === "MEDIUM" ? value : "UNQUALIFIED";
  }

  function ballIdentityStatus(pEye, action = null) {
    if (action && action.status !== "AVAILABLE") return "CANDIDATE_ONLY";
    const executionStatus = pEye?.execution_status || pEye?.status;
    if (executionStatus && !["V3_APPLIED", "V3_DUAL_WRIST_RELEASE_FALLBACK"].includes(executionStatus)
      && !(["V3_OPPOSITE_ARM_ACTION_RETRY", "V3_POSE_EVENT_ACTION_RETRY",
        "V3_MATCHING_EPOCH_PRESERVED_STRONGER_AVAILABLE_A2"].includes(executionStatus)
        && pEye?.publishable === true)) return "CANDIDATE_ONLY";
    const qualification = pEye?.evidence_status || pEye?.qualification;
    if (!qualification) return "LEGACY_UNVERIFIED";
    const status = typeof qualification === "string" ? qualification : qualification.status;
    return status === "AVAILABLE" ? "CONFIRMED" : "CANDIDATE_ONLY";
  }

  function releaseEventLabel(pEye, action) {
    const epoch = pEye?.release_epoch_frames;
    if (pEye?.publishable === true && Array.isArray(epoch) && epoch.length === 2
      && epoch.every(Number.isInteger) && epoch[0] <= epoch[1]
      && epoch[1] === action?.release_frame) {
      return `离手约第${epoch[0] + 1}～${epoch[1] + 1}帧`;
    }
    return "离手附近";
  }

  function releaseRelativeText(event) {
    const range = event?.relative_to_release_ms_range;
    if (Array.isArray(range) && range.length === 2 && range.every(Number.isFinite)) {
      return `${range[0]}～${range[1]} ms`;
    }
    return Number.isFinite(event?.relative_to_release_ms) ? `${event.relative_to_release_ms} ms` : null;
  }

  function failureReason(measurement, track) {
    const values = [measurement?.release_state?.reason, measurement?.reason, track?.reason, ...(measurement?.risk_flags || []), ...(measurement?.measurement_quality?.issues || []), ...(measurement?.measurement_quality?.warnings || []), ...(track?.warnings || [])].filter(Boolean);
    const rule = values.map((value) => failureRules.find((item) => item.pattern.test(value))).find(Boolean);
    if (rule) return { ...rule, raw: values };
    return { title: "这次还不能准确计算球速和出手角度", advice: "请从侧面或斜侧面固定拍摄，并完整拍到球员和出手后的篮球。", raw: values };
  }

  function analysisSummary(measurement, track, quality = null) {
    const state = measurement?.release_state;
    const level = qualification(measurement);
    const qualified = (level === "HIGH" || level === "MEDIUM") && (!quality || quality.flight_trajectory_ready);
    const flight = !quality || quality.flight_trajectory_ready ? measurement?.trusted_flight : null;
    const visibleBallFrames = (quality?.shot_motion?.direct_frame_count || 0)
      + (quality?.shot_motion?.verified_tracking_frame_count || 0)
      + (quality?.free_flight?.direct_frame_count || 0)
      + (quality?.post_release_observed?.displayable ? quality.post_release_observed.direct_frame_count || 0 : 0);
    return {
      qualified,
      trajectoryReady: quality ? visibleBallFrames > 0 : Boolean(flight),
      level,
      reliabilityLabel: reliabilityLabels[level],
      releaseTime: qualified ? state?.release_time ?? measurement?.release_time ?? null : null,
      speed: qualified ? state?.speed_mps ?? null : null,
      angle: qualified ? state?.elevation_angle_deg ?? null : null,
      supportMs: flight?.temporal_span_ms ?? null,
      observations: flight?.point_count ?? track?.detection_frame_count ?? 0,
      failure: qualified ? null : quality && !quality.flight_trajectory_ready
        ? { title: visibleBallFrames > 0 ? "可以回看球路，但不能准确计算球速和角度" : "没有拍清球路，但仍可分析身体动作", advice: quality.reason, raw: [] }
        : failureReason(measurement, track),
    };
  }

  function coachingSummary(action) {
    if (!action || action.status !== "AVAILABLE") {
      return {
        available: false,
        headline: "这次还不能可靠分析投篮动作",
        observation: action?.reason || "没有看清球离手的时刻，或人体骨架不够连续。",
        focus: "先把完整动作拍清楚",
        cue: "下一次从稳定侧面完整拍到脚、身体、双臂和球离手后的随挥。",
      };
    }
    if (action.timing_quality?.supports_physical_timing === false) return {
      available: true,
      headline: "视频时间轴包含定格或重复画面",
      observation: "仍可逐帧回看身体与篮球的位置，但本次不换算毫秒、速度或腿手协调时序。",
      focus: "先核对画面，不判断节奏",
      cue: "如需时序分析，请上传未经慢放、定格或剪辑的原始正常速度视频。",
    };
    const knee = action.peak_knee_extension;
    const elbow = action.peak_elbow_extension;
    const follow = action.follow_through_arm_evidence;
    const gap = action.knee_to_elbow_peak_ms;
    const deepest = action.deepest_knee_bend;
    const intervalRelease = action.release_event_status === "CONFIRMED_P_EYE_INTERVAL";
    const chain = [
      deepest && releaseRelativeText(deepest) && `最低蓄力点相对离手 ${releaseRelativeText(deepest)}`,
      hasMeasuredKneeExtension(action) && knee && releaseRelativeText(knee) && `膝部峰值伸展相对离手 ${releaseRelativeText(knee)}`,
      elbow && releaseRelativeText(elbow) && `肘部峰值伸展相对离手 ${releaseRelativeText(elbow)}`,
      intervalRelease ? "球在确认区间内离手" : "球离手 0 ms",
      action.pelvis_apex && releaseRelativeText(action.pelvis_apex) && `身体最高点相对离手 ${releaseRelativeText(action.pelvis_apex)}`,
    ].filter(Boolean).join(" → ");
    if (!follow) {
      return { available: true, headline: "看清了出手过程，但随挥没有拍完整", observation: chain, focus: "先检查随挥", cue: "球离手后保持投篮臂向上伸展和手腕自然下压，直到球接近篮筐。" };
    }
    if (follow.wrist_above_shoulder_fraction < 0.5) {
      return { available: true, headline: "这次先检查随挥", observation: `${chain}。球离手后，大部分画面里投篮手腕已经低于肩膀。`, focus: "投篮臂可能放下得较早", cue: "下一球只专注一件事：球离手后保持投篮手腕在肩膀上方，不要急着收臂。" };
    }
    const timing = !hasMeasuredKneeExtension(action) || gap == null ? "没有稳定测出腿部和投篮臂的先后关系" : `腿部和投篮臂的主要伸展相隔 ${Math.abs(gap)} ms`;
    return { available: true, headline: "这次没有发现需要优先修改的明显问题", observation: `${chain}。${timing}；球离手后，投篮手腕保持在肩膀上方的画面占 ${Math.round(follow.wrist_above_shoulder_fraction * 100)}%。`, focus: "先保持现在的动作", cue: "下一球先不要同时改多个动作；保持当前节奏，并观察落点是偏左、偏右、偏长还是偏短。" };
  }

  function coachingChecklist(action, measurement) {
    if (!action || action.status !== "AVAILABLE") return [{ title: "动作画面", observation: action?.reason || "没有连续看清身体动作。", interpretation: "这次不判断动作好坏。", state: "warn" }];
    if (action.timing_quality?.supports_physical_timing === false) return [{
      title: "视频时间轴",
      observation: "检测到长时间定格或重复画面；空间位置仍可逐帧回看。",
      interpretation: "本次不输出毫秒、速度或腿手协调时序。",
      state: "warn",
    }];
    const deepest = action.deepest_knee_bend;
    const motion = action.loading_to_release_motion || {};
    const knee = action.peak_knee_extension;
    const elbow = action.peak_elbow_extension;
    const follow = action.follow_through_arm_evidence;
    const trusted = measurement?.trusted_flight;
    const qualified = qualification(measurement) !== "UNQUALIFIED";
    return [
      {
        title: "1. 下沉与蓄力",
        observation: deepest ? `膝角最低约 ${deepest.angle_deg}°，相对离手 ${releaseRelativeText(deepest) || "时间未定"}。` : "未稳定定位最低蓄力点。",
        interpretation: "用来查看身体是否完成了连续的下沉和起身。单次膝盖角度不能直接说明动作好坏。",
        state: deepest ? "ok" : "warn",
      },
      {
        title: "2. 腿部和投篮臂的配合",
        observation: hasMeasuredKneeExtension(action) && knee && elbow && action.knee_to_elbow_peak_ms != null ? `腿部主要伸展相对离手 ${releaseRelativeText(knee) || "时间未定"}，投篮臂相对离手 ${releaseRelativeText(elbow) || "时间未定"}；两者相隔 ${Math.abs(action.knee_to_elbow_peak_ms)} ms。` : "没有稳定测出腿部和投篮臂的先后关系。",
        interpretation: motion.knee_extension_deg != null && motion.elbow_extension_deg != null ? `从最低点到出手，膝盖角度增加 ${motion.knee_extension_deg}°，投篮肘角度增加 ${motion.elbow_extension_deg}°。${hasMeasuredKneeExtension(action) ? "可以比较两处伸展的时序。" : "膝部变化太小，不宜据此判断腿和手是否脱节。"}` : "目前不能完整比较腿部和投篮臂的动作幅度。",
        state: hasMeasuredKneeExtension(action) && knee && elbow && action.knee_to_elbow_peak_ms != null ? "ok" : "warn",
      },
      {
        title: "3. 球离手时的位置",
        observation: action.release_height_body_heights != null ? `球离手时的高度约为画面中身体高度的 ${action.release_height_body_heights} 倍；球心与手腕的距离约为身体高度的 ${action.hand_ball_distance_body_heights_at_release ?? "—"} 倍。` : "球离手时，球员和篮球的位置没有同时看清。",
        interpretation: "这些数据用来核对出手点、手腕和篮球是否属于同一次动作，不用于给姿势打分。",
        state: action.release_height_body_heights != null ? "ok" : "warn",
      },
      {
        title: "4. 身体上升与出手",
        observation: action.pelvis_apex ? `身体最高点相对离手 ${releaseRelativeText(action.pelvis_apex) || "时间未定"}。${action.loading_to_release_pelvis_sway_body_heights != null ? `从下沉到出手，身体横向移动约为身高的 ${action.loading_to_release_pelvis_sway_body_heights} 倍。` : "横移幅度因离手区间不确定而暂不发布。"}` : "没有稳定找到身体最高点。",
        interpretation: "用来查看球离手时身体还在上升、接近最高点，还是已经开始下落，以及身体是否明显向旁边移动。",
        state: action.pelvis_apex ? "ok" : "warn",
      },
      {
        title: "5. 上身姿态",
        observation: action.loading_to_release_torso_lean_change_deg != null ? `从下沉最低点到出手，上身倾斜变化约 ${Math.abs(action.loading_to_release_torso_lean_change_deg)}°。` : "没有连续看清上身姿态的变化。",
        interpretation: "这里只描述画面中看到的上身变化，单个机位不能判断真实的立体旋转。",
        state: action.loading_to_release_torso_lean_change_deg != null ? "ok" : "warn",
      },
      {
        title: "6. 随挥",
        observation: follow ? `球离手后 ${follow.window_ms[0]}–${follow.window_ms[1]} ms，投篮手腕保持在肩膀上方的画面占 ${Math.round(follow.wrist_above_shoulder_fraction * 100)}%，肘角中间值为 ${follow.median_elbow_angle_deg}°。` : "球离手后没有连续看清投篮手臂。",
        interpretation: follow && follow.wrist_above_shoulder_fraction < 0.5 ? "大部分画面里投篮臂已经放下，可以优先检查是否收臂过早。" : "用来检查球离手后，投篮臂是否继续伸展并保持。",
        state: follow ? "ok" : "warn",
      },
      {
        title: "7. 篮球路线",
        observation: trusted ? `第 ${displayFrame(trusted.start_frame)}–${displayFrame(trusted.end_frame)} 帧连续看到了篮球，共记录 ${trusted.point_count} 个位置。` : "没有连续看清篮球的飞行路线。",
        interpretation: qualified ? "这次可以进一步计算球速和出手角度。" : trusted ? "篮球路线可以回看，但缺少可靠的距离参照，因此不显示真实球速或立体角度。" : "这次不能用篮球路线解释投篮结果。",
        state: trusted ? "ok" : "warn",
      },
    ];
  }

  function detectBallLoadingSequence(action, frames) {
    const deepestFrame = action?.deepest_knee_bend?.frame_index;
    const descentOnset = action?.phases?.find((phase) => phase.key === "loading")?.start_frame;
    if (!Number.isFinite(deepestFrame) || !Number.isFinite(descentOnset) || deepestFrame <= descentOnset) return null;
    const observed = (frames || []).filter((frame) => frame.frame_index >= Math.max(0, action.release_frame - 30)
      && frame.frame_index <= action.release_frame + 8 && frame.selected_ball_observation && frame.pose?.keypoints?.length >= 17)
      .map((frame) => ({
        frame,
        ballX: Number(frame.center_x_px),
        ballY: Number(frame.center_y_px),
      })).filter((row) => Number.isFinite(row.ballX) && Number.isFinite(row.ballY));
    const rows = observed.filter(({ frame }) => frame.frame_index <= deepestFrame)
      .map(({ frame, ballX, ballY }) => {
        const points = frame.pose.keypoints;
        const reliable = (index) => points[index] && (points[index].confidence || 0) >= 0.25 ? points[index] : null;
        const nose = reliable(0);
        const leftShoulder = reliable(5);
        const rightShoulder = reliable(6);
        const leftHip = reliable(11);
        const rightHip = reliable(12);
        const leftAnkle = reliable(15);
        const rightAnkle = reliable(16);
        if (!nose || !leftShoulder || !rightShoulder || !leftHip || !rightHip
          || !leftAnkle || !rightAnkle || !Number.isFinite(frame.center_y_px)) return null;
        const pelvisY = (leftHip.y + rightHip.y) / 2;
        return {
          frameIndex: frame.frame_index,
          ballX,
          ballY,
          noseX: nose.x,
          shoulderY: (leftShoulder.y + rightShoulder.y) / 2,
          relativeBallY: ballY - pelvisY,
          bodyHeight: Math.abs((leftAnkle.y + rightAnkle.y) / 2 - nose.y),
        };
      }).filter(Boolean);
    const before = rows.filter((row) => row.frameIndex <= descentOnset);
    const during = rows.filter((row) => row.frameIndex >= descentOnset && row.frameIndex <= deepestFrame);
    if (before.length < 4 || during.length < 4) return null;
    const scaleValues = rows.map((row) => row.bodyHeight).filter((value) => value > 1).sort((a, b) => a - b);
    const scale = scaleValues[Math.floor(scaleValues.length / 2)];
    if (!scale) return null;
    const high = before.reduce((best, row) => row.relativeBallY < best.relativeBallY ? row : best);
    const earlyStart = before.find((row) => row.frameIndex < high.frameIndex
      && (row.relativeBallY - high.relativeBallY) / scale >= 0.12) || before[0];
    const lowDuring = during.reduce((lowest, row) => row.relativeBallY > lowest.relativeBallY ? row : lowest);
    const earlyLift = (earlyStart.relativeBallY - high.relativeBallY) / scale;
    const downwardReturn = (lowDuring.relativeBallY - high.relativeBallY) / scale;
    const kneeBend = Number(action.deepest_knee_bend?.angle_deg);
    const onsetKnee = action.series?.find((row) => row.frame_index === descentOnset)?.knee_angle_deg;
    const bendAmount = Number.isFinite(onsetKnee) && Number.isFinite(kneeBend) ? onsetKnee - kneeBend : null;
    const flagged = earlyStart.frameIndex < high.frameIndex && earlyLift >= 0.12 && downwardReturn >= 0.08
      && high.ballY <= high.shoulderY
      && Number.isFinite(onsetKnee) && onsetKnee >= 160 && Number.isFinite(bendAmount) && bendAmount >= 15;
    const releaseFlight = observed.filter(({ frame }) => frame.frame_index >= action.release_frame && frame.frame_index <= action.release_frame + 8);
    const flightDx = releaseFlight.length >= 3 ? releaseFlight.at(-1).ballX - releaseFlight[0].ballX : 0;
    const forwardSign = Math.abs(flightDx) >= scale * 0.05 ? Math.sign(flightDx) : 0;
    const behindRows = forwardSign ? during.map((row) => ({
      ...row,
      behindBodyHeights: -((row.ballX - row.noseX) * forwardSign) / scale,
    })) : [];
    const furthestBehind = behindRows.reduce((best, row) => !best || row.behindBodyHeights > best.behindBodyHeights ? row : best, null);
    const headPath = furthestBehind && furthestBehind.behindBodyHeights >= 0.08 ? {
      status: "FLAGGED",
      start_frame: Math.min(descentOnset + 1, deepestFrame),
      end_frame: deepestFrame,
      furthest_frame: furthestBehind.frameIndex,
      behind_head_body_heights: Number(furthestBehind.behindBodyHeights.toFixed(3)),
    } : null;
    return {
      status: flagged ? "FLAGGED" : "OBSERVED",
      classification: flagged ? "early_ball_set_then_dip" : "continuous_or_inconclusive",
      early_lift: { start_frame: earlyStart.frameIndex, end_frame: high.frameIndex, body_heights: Number(earlyLift.toFixed(3)) },
      continued_loading: { start_frame: Math.min(descentOnset + 1, deepestFrame), end_frame: deepestFrame, ball_downward_return_body_heights: Number(downwardReturn.toFixed(3)), knee_bend_deg: bendAmount == null ? null : Number(bendAmount.toFixed(1)) },
      evidence_frame_count: rows.length,
      basis: "direct_ball_relative_to_pelvis_and_knee_sequence",
      head_path: headPath,
    };
  }

  function detectMovingShotCollectionStart(action, frames) {
    const release = Number(action?.release_frame);
    if (!Number.isFinite(release)) return null;
    const rows = (frames || []).filter((frame) => frame.frame_index >= release - 25
      && frame.frame_index <= release - 2 && frame.selected_ball_observation && frame.pose?.keypoints?.length >= 17)
      .map((frame) => {
        const points = frame.pose.keypoints;
        const reliable = (index) => points[index] && (points[index].confidence || 0) >= 0.25 ? points[index] : null;
        const nose = reliable(0);
        const ankles = [reliable(15), reliable(16)].filter(Boolean);
        const wrists = [reliable(9), reliable(10)].filter(Boolean);
        if (!nose || ankles.length < 2 || !wrists.length) return null;
        const bodyHeight = Math.abs((ankles[0].y + ankles[1].y) / 2 - nose.y);
        if (bodyHeight <= 1 || !Number.isFinite(frame.center_x_px) || !Number.isFinite(frame.center_y_px)) return null;
        const distance = Math.min(...wrists.map((point) => Math.hypot(frame.center_x_px - point.x, frame.center_y_px - point.y))) / bodyHeight;
        return { frameIndex: frame.frame_index, distance };
      }).filter(Boolean);
    if (rows.length < 4) return null;
    const lastDetached = rows.filter((row) => row.distance > 0.16).at(-1);
    if (!lastDetached) return null;
    const collected = rows.find((row) => row.frameIndex > lastDetached.frameIndex && row.distance <= 0.15);
    return collected?.frameIndex ?? null;
  }

  function detectReleaseTrackReattachment(action, frames) {
    const release = Number(action?.release_frame);
    if (!Number.isFinite(release)) return null;
    const rows = (frames || []).filter((frame) => frame.frame_index >= release - 8
      && frame.frame_index <= release && frame.selected_ball_observation && frame.pose?.keypoints?.length >= 17)
      .map((frame) => {
        const points = frame.pose.keypoints;
        const nose = points[0];
        const ankles = [points[15], points[16]];
        const wrists = [points[9], points[10]].filter((point) => (point?.confidence || 0) >= 0.25);
        if (!nose || ankles.some((point) => !point) || !wrists.length) return null;
        const height = Math.abs((ankles[0].y + ankles[1].y) / 2 - nose.y);
        if (height < 20) return null;
        return {
          frame: frame.frame_index,
          distance: Math.min(...wrists.map((point) => Math.hypot(frame.center_x_px - point.x, frame.center_y_px - point.y))) / height,
          confidence: Number(frame.selected_ball_observation.confidence) || 0,
        };
      }).filter(Boolean);
    for (const far of rows.filter((row) => row.distance >= 0.45 && row.confidence >= 0.5)) {
      const near = rows.find((row) => row.frame > far.frame && row.frame - far.frame <= 4 && row.distance <= 0.12);
      if (near && rows.some((row) => row.frame > near.frame && row.frame - near.frame <= 3 && row.distance >= 0.45)) {
        return { status: "UNSTABLE", reason: "ball_track_returns_to_hand_before_strict_release", start_frame: far.frame, end_frame: release };
      }
    }
    return null;
  }

  function detectPoseViewContext(action, frames) {
    const release = Number(action?.release_frame);
    if (!Number.isFinite(release)) return { status: "UNCERTAIN", reason: "missing_release" };
    const bodyRows = (frames || []).filter((frame) => frame.frame_index >= release - 20
      && frame.frame_index <= release && frame.pose?.keypoints?.length >= 17)
      .map((frame) => {
        const points = frame.pose.keypoints;
        const reliable = (index) => points[index] && (points[index].confidence || 0) >= 0.25 ? points[index] : null;
        const nose = reliable(0); const leftEar = reliable(3); const rightEar = reliable(4);
        const leftShoulder = reliable(5); const rightShoulder = reliable(6);
        const leftHip = reliable(11); const rightHip = reliable(12);
        if (!leftShoulder || !rightShoulder || !leftHip || !rightHip) return null;
        const shoulderWidth = Math.abs(leftShoulder.x - rightShoulder.x);
        const hipWidth = Math.abs(leftHip.x - rightHip.x);
        const torsoHeight = Math.abs((leftHip.y + rightHip.y - leftShoulder.y - rightShoulder.y) / 2);
        if (shoulderWidth <= 2 || torsoHeight <= 2) return null;
        return {
          frameIndex: frame.frame_index,
          earOrder: leftEar && rightEar ? (leftEar.x - rightEar.x) / shoulderWidth : null,
          noseOutsideEars: nose && leftEar && rightEar
            ? Math.max(Math.min(leftEar.x, rightEar.x) - nose.x, nose.x - Math.max(leftEar.x, rightEar.x), 0) / shoulderWidth : null,
          noseEarCenterOffset: nose && leftEar && rightEar && Math.abs(leftEar.x - rightEar.x) > 2
            ? Math.abs(nose.x - (leftEar.x + rightEar.x) / 2) / Math.abs(leftEar.x - rightEar.x) : null,
          rearOrdered: leftShoulder.x < rightShoulder.x && leftHip.x < rightHip.x,
          shoulderWidthRatio: shoulderWidth / torsoHeight,
          hipWidthRatio: hipWidth / torsoHeight,
        };
      }).filter(Boolean);
    if (bodyRows.length < 8) return { status: "UNCERTAIN", reason: "insufficient_pose_frames" };
    // Collapsed shoulder/hip geometry can create a fictitious face profile
    // exactly during release; use the stable torso rows when there are enough.
    const stableRows = bodyRows.filter((row) => row.shoulderWidthRatio >= 0.20 && row.hipWidthRatio >= 0.12);
    const viewRows = stableRows.length >= 8 ? stableRows : bodyRows;
    const faceRows = viewRows.filter((row) => Number.isFinite(row.earOrder));
    const earOrders = faceRows.map((row) => row.earOrder).sort((a, b) => a - b);
    const medianEarOrder = earOrders.length ? earOrders[Math.floor(earOrders.length / 2)] : null;
    const sideFaceRows = viewRows.map((row) => row.noseOutsideEars).filter(Number.isFinite).sort((a, b) => a - b);
    const sideFaceVisible = sideFaceRows.length >= 8 && sideFaceRows[Math.floor(sideFaceRows.length / 2)] >= 0.3;
    const rearOrderFraction = viewRows.filter((row) => row.rearOrdered).length / viewRows.length;
    const shoulderRatios = viewRows.map((row) => row.shoulderWidthRatio).sort((a, b) => a - b);
    const hipRatios = viewRows.map((row) => row.hipWidthRatio).sort((a, b) => a - b);
    const medianShoulderRatio = shoulderRatios[Math.floor(shoulderRatios.length / 2)];
    const medianHipRatio = hipRatios[Math.floor(hipRatios.length / 2)];
    const faceConfirmedRear = faceRows.length >= 8 && medianEarOrder <= -0.35 && rearOrderFraction >= 0.7
      && medianShoulderRatio >= 0.20 && medianHipRatio >= 0.08;
    const faceConfirmedFront = faceRows.length >= 8 && medianEarOrder >= 0.35 && rearOrderFraction <= 0.4
      && !sideFaceVisible && medianShoulderRatio >= 0.45 && medianHipRatio >= 0.25;
    const faceOffsets = viewRows.map(row => row.noseEarCenterOffset).filter(Number.isFinite).sort((a, b) => a - b);
    const centeredFrontFace = faceOffsets.length >= 8 && faceOffsets[Math.floor(faceOffsets.length / 2)] <= 0.25;
    const bodyConfirmedRear = rearOrderFraction >= 0.85 && medianShoulderRatio >= 0.25 && medianHipRatio >= 0.12;
    const releaseRows = viewRows.filter((row) => row.frameIndex >= release - 11);
    const releaseRearFraction = releaseRows.filter((row) => row.rearOrdered).length / releaseRows.length;
    const releaseShoulderRatios = releaseRows.map((row) => row.shoulderWidthRatio).sort((a, b) => a - b);
    const releaseHipRatios = releaseRows.map((row) => row.hipWidthRatio).sort((a, b) => a - b);
    const releaseSideFaces = releaseRows.map((row) => row.noseOutsideEars).filter(Number.isFinite).sort((a, b) => a - b);
    const releaseFaceVisible = releaseSideFaces.length >= 8 && releaseSideFaces[Math.floor(releaseSideFaces.length / 2)] >= 0.3;
    const releaseConfirmedRear = releaseRows.length >= 8 && releaseRearFraction >= 0.85 && !releaseFaceVisible
      && releaseShoulderRatios[Math.floor(releaseShoulderRatios.length / 2)] >= 0.25
      && releaseHipRatios[Math.floor(releaseHipRatios.length / 2)] >= 0.12;
    if (!releaseConfirmedRear && sideFaceVisible && rearOrderFraction >= 0.85 && medianEarOrder <= -0.35) return {
      status: "OBLIQUE_OR_UNCERTAIN",
      evidence_frame_count: bodyRows.length,
      median_ear_order_shoulder_widths: Number(medianEarOrder.toFixed(3)),
      rear_order_fraction: Number(rearOrderFraction.toFixed(3)),
      view_basis: "face_body_conflict",
    };
    if (faceConfirmedFront) return {
      // Ear ordering alone stays frontal when the shooter turns into a side profile.
      status: centeredFrontFace ? "FRONT_VIEW" : "OBLIQUE_OR_UNCERTAIN",
      evidence_frame_count: bodyRows.length,
      median_ear_order_shoulder_widths: Number(medianEarOrder.toFixed(3)),
      rear_order_fraction: Number(rearOrderFraction.toFixed(3)),
      view_basis: centeredFrontFace ? "face_and_body_order" : "face_body_conflict",
    };
    if ((!sideFaceVisible && (faceConfirmedRear || bodyConfirmedRear)) || releaseConfirmedRear) return {
      status: "REAR_VIEW",
      evidence_frame_count: bodyRows.length,
      median_ear_order_shoulder_widths: Number.isFinite(medianEarOrder) ? Number(medianEarOrder.toFixed(3)) : null,
      rear_order_fraction: Number(rearOrderFraction.toFixed(3)),
      view_basis: releaseConfirmedRear ? "release_window_body_order" : faceConfirmedRear ? "face_and_body_order" : "body_order",
    };
    const rawRearFraction = bodyRows.filter((row) => row.rearOrdered).length / bodyRows.length;
    const rawShoulders = bodyRows.map((row) => row.shoulderWidthRatio).sort((a, b) => a - b);
    const rawHips = bodyRows.map((row) => row.hipWidthRatio).sort((a, b) => a - b);
    const rawSideFaces = bodyRows.map((row) => row.noseOutsideEars).filter(Number.isFinite).sort((a, b) => a - b);
    if (rawRearFraction >= 0.85 && rawShoulders[Math.floor(rawShoulders.length / 2)] >= 0.25
      && rawHips[Math.floor(rawHips.length / 2)] >= 0.12
      && !(rawSideFaces.length >= 8 && rawSideFaces[Math.floor(rawSideFaces.length / 2)] >= 0.3)) return {
      status: "REAR_VIEW",
      evidence_frame_count: bodyRows.length,
      median_ear_order_shoulder_widths: Number.isFinite(medianEarOrder) ? Number(medianEarOrder.toFixed(3)) : null,
      rear_order_fraction: Number(rawRearFraction.toFixed(3)),
      view_basis: "body_order",
    };
    return {
      status: "SIDE_OR_FRONT",
      evidence_frame_count: bodyRows.length,
      median_ear_order_shoulder_widths: Number.isFinite(medianEarOrder) ? Number(medianEarOrder.toFixed(3)) : null,
      rear_order_fraction: Number(rearOrderFraction.toFixed(3)),
    };
  }

  function viewScopeNotice(action, frames, camera, identityConfirmed = true) {
    if (action?.status !== "AVAILABLE") return null;
    const view = detectPoseViewContext(action, frames);
    const cameraRestricted = ["diagonal", "front_or_back", "unknown"].includes(camera?.view);
    const motion = action.camera_motion;
    const displacementNeedsReview = action.post_release_lateral_drift?.status === "FLAGGED"
      && Number(action.post_release_lateral_drift.body_heights) >= .25;
    const motionNotice = displacementNeedsReview && motion?.status && motion.status !== "STABLE" ? {
      title: motion.status === "MOVING" ? "拍摄时镜头有移动" : "这段还不能确认镜头是否稳定",
      detail: motion.status === "MOVING"
        ? "画面里人和球的位置变化，也受镜头移动影响。身体实际移动了多少，这次还分不清。"
        : "镜头是否稳定还不确定，身体实际移动了多少也暂时看不准。",
      allowed: identityConfirmed ? "身体关节动作、篮球离手和随挥。" : "清楚的身体动作；篮球与离手仍需进一步看清。",
      withheld: "真实的身体漂移和落地失稳（画面横移可能来自镜头移动）。",
      recommendation: "固定手机，保持同一机位拍完整次投篮。",
    } : null;
    if (view.status === "SIDE_OR_FRONT" && !cameraRestricted) return motionNotice;
    const rear = view.status === "REAR_VIEW";
    const front = view.status === "FRONT_VIEW";
    return {
      status: view.status,
      title: rear ? "这段更偏背面拍摄" : front ? "这段更偏正面拍摄" : "这段先看动作顺序",
      detail: (rear
        ? "这段更偏背面拍摄，手臂和身体容易重叠。可以回看清楚的动作，精细侧面角度暂不评价。"
        : front
          ? "这段更偏正面拍摄，手臂和身体容易重叠。可以回看清楚的动作，精细侧面角度暂不评价。"
        : "清楚的动作顺序可以回看；当前画面里的侧面角度和身体前后倾斜，暂不作精确比较。") + (motionNotice ? ` ${motionNotice.detail}` : ""),
      allowed: identityConfirmed ? "已经看清的篮球位置与离手、动作的大致顺序和随挥。球路能否连起来，在篮球路线里单独说明。"
        : "清楚的身体姿态；篮球与离手还没确认，不据此比较人球顺序、球路或随挥时机。",
      withheld: "细小肘膝角度、腿手伸展峰值差、躯干倾斜方向、左右漂移和落地横移。",
      recommendation: "下次把镜头放在投篮手一侧，与投篮方向大致垂直；从下沉前开始拍，让双脚、全身、篮球和篮筐持续同框。",
    };
  }

  function shotPhasePeak(action, metric, fallback) {
    const deepest = action?.deepest_knee_bend?.frame_index;
    const release = action?.release_frame;
    const series = action?.series || [];
    if (!Number.isFinite(deepest) || !Number.isFinite(release) || series.length < 3) return fallback || null;
    const candidates = [];
    for (let index = 1; index < series.length - 1; index += 1) {
      const previous = series[index - 1];
      const item = series[index];
      const following = series[index + 1];
      if (item.frame_index < deepest || item.frame_index > release + 1) continue;
      if (!Number.isFinite(previous[metric]) || !Number.isFinite(following[metric])) continue;
      const elapsed = Number(following.time_s) - Number(previous.time_s);
      if (!(elapsed > 0)) continue;
      candidates.push({
        frame_index: item.frame_index,
        relative_to_release_ms: 0,
        angular_speed_deg_s: Number(((following[metric] - previous[metric]) / elapsed).toFixed(1)),
      });
    }
    if (!candidates.length) return fallback || null;
    const peak = candidates.reduce((best, item) => item.angular_speed_deg_s > best.angular_speed_deg_s ? item : best);
    const fps = series.length > 1 && Number(series[1].time_s) > Number(series[0].time_s)
      ? 1 / (Number(series[1].time_s) - Number(series[0].time_s)) : 30;
    peak.relative_to_release_ms = Math.round((peak.frame_index - release) * 1000 / fps);
    return peak;
  }

  function coachPlan(action) {
    if (action?.status === "AVAILABLE" && action.release_event_status === "UNVERIFIED_FALLBACK") return {
      available: false,
      headline: "看到了身体动作，但没能确认球何时离手",
      strengths: [],
      reviews: [{ title: "本次只能回看动作", detail: "身体动作能看清，球离开手的那一刻还没看清。", frameIndex: action.release_frame }],
      drill: "保持原动作，重拍时让篮球、双手和全身一直留在画面里。",
      primary: null,
      impact: "出手时刻不确定时，继续分析动作先后顺序容易给出错误建议。",
      screeningVersion: "experimental_single_shot_v1",
    };
    if (!action || action.status !== "AVAILABLE") return {
      available: false,
      headline: "没有找到可确认的完整投篮",
      strengths: [],
      reviews: [{
        title: "完整投篮过程还没看清",
        detail: "这段视频可能没有完整投篮，或持球、离手和随挥没有连续拍清。",
        frameIndex: null,
      }],
      drill: "如果要分析投篮，请上传一条只包含一个完整投篮的侧面视频，把双脚、身体、篮球和随挥都拍进画面。",
      primary: null,
      impact: "先看清持球到出手的完整过程，再讨论怎么调整。",
      screeningVersion: "experimental_single_shot_v1",
    };
    if (action.timing_quality?.supports_physical_timing === false) {
      const primary = {
        code: "timing_context",
        title: "视频时间轴包含定格或重复画面",
        detail: "身体与篮球的位置仍可逐帧回看，但这段视频不能用于换算毫秒、速度或腿手协调时序。",
        frameIndex: action.timing_quality?.evidence?.start_frame ?? null,
        rule: null,
      };
      return {
        available: true,
        headline: primary.title,
        strengths: [], reviews: [primary], primary,
        drill: "如需节奏和速度分析，请上传未经慢放、定格或剪辑的原始正常速度视频。",
        impact: "这段可以逐帧看姿态。计算真实动作时间需要正常速度的原片。",
        ideal: null,
        screeningVersion: "experimental_single_shot_v1",
      };
    }
    if (action.pose_identity_continuity?.status === "UNSTABLE") return {
      available: false,
      headline: "中间一段没能连续跟住投篮者",
      strengths: [],
      reviews: [{ title: "这段没能接起来的画面", detail: `第 ${displayFrame(action.pose_identity_continuity.start_frame)}～${displayFrame(action.pose_identity_continuity.end_frame)} 帧，${poseContinuityReason(action.pose_identity_continuity)}；暂不比较动作先后。`, frameIndex: action.pose_identity_continuity.end_frame }],
      drill: "请上传一条未经剪切、只包含一位投手的连续视频，并保持全身清晰入镜。",
      primary: null,
      impact: "这段身体位置没能连续对应，暂时不比较动作先后和横向移动。",
      screeningVersion: "experimental_single_shot_v1",
    };
    if (Number.isFinite(action.subject_height_frame_fraction)
      && action.subject_height_frame_fraction < 0.16) return {
      available: false,
      headline: "人物在画面里太小，还看不清动作细节",
      strengths: [],
      reviews: [{
        title: "关节和手部看不清",
        detail: `投手身高只占画面高度约 ${Math.round(action.subject_height_frame_fraction * 100)}%，不足以稳定比较关节和人球时序。`,
        frameIndex: action.release_frame,
      }],
      drill: "请把镜头移近，让投手全身约占画面高度的六分之一以上，同时保留双脚、篮球和随挥。",
      primary: null,
      impact: "人物太小，关节位置容易认偏，暂时判断不了动作。",
      screeningVersion: "experimental_single_shot_v1",
    };
    const loadingWindow = action.phases?.find((item) => item.key === "loading");
    if (Number.isFinite(loadingWindow?.start_frame) && Number.isFinite(loadingWindow?.end_frame)
      && loadingWindow.start_frame > loadingWindow.end_frame) return {
      available: false,
      headline: "这次没看准下蹲从哪里开始",
      strengths: [],
      reviews: [{ title: "下蹲这段还没看清", detail: "下蹲的起止位置没认准，脚步和举球的先后还判断不了。", frameIndex: loadingWindow.end_frame }],
      drill: "请拍完整的收球、下沉、起身和离手过程，再比较各阶段顺序。",
      primary: null,
      impact: "先看清下蹲到起身的过程，再比较脚步和举球的顺序。",
      screeningVersion: "experimental_single_shot_v1",
    };
    const strengths = [];
    const reviews = [];
    const follow = action.follow_through_arm_evidence;
    const shootingArmSupported = action.shooting_side_reliability?.status === "SUPPORTED";
    const sway = action.loading_to_release_pelvis_sway_body_heights;
    const torso = action.loading_to_release_torso_lean_change_deg;
    const kneePeak = shotPhasePeak(action, "knee_angle_deg", action.peak_knee_extension);
    const elbowPeak = shotPhasePeak(action, "elbow_angle_deg", action.peak_elbow_extension);
    const gap = kneePeak && elbowPeak
      ? elbowPeak.relative_to_release_ms - kneePeak.relative_to_release_ms
      : action.knee_to_elbow_peak_ms;
    const apex = action.pelvis_apex?.relative_to_release_ms;
    const ballLoading = action.ball_loading_sequence;
    const deepestFrame = action.deepest_knee_bend?.frame_index;
    const deepestRow = action.series?.find((row) => row.frame_index === deepestFrame);
    const releaseRow = action.series?.find((row) => row.frame_index === action.release_frame);
    const loadingDurationMs = action.release_event_status === "CONFIRMED_P_EYE_INTERVAL" ? null : deepestRow && releaseRow
      ? Math.round((releaseRow.time_s - deepestRow.time_s) * 1000)
      : Number.isFinite(deepestFrame) ? Math.round((action.release_frame - deepestFrame) * 1000 / 30) : null;
    const loadingPhase = action.phases?.find((item) => item.key === "loading");
    const approachRows = (action.series || []).filter((row) => row.frame_index <= deepestFrame
      && Number.isFinite(row.pelvis_x_px) && Number.isFinite(row.body_height_px));
    const approachDelta = approachRows.length >= 6
      ? approachRows.at(-1).pelvis_x_px - approachRows[0].pelvis_x_px : 0;
    const approachSteps = approachRows.slice(1).map((row, index) => row.pelvis_x_px - approachRows[index].pelvis_x_px);
    const approachTravel = approachRows.length >= 6 && Number.isFinite(loadingPhase?.start_frame)
      && deepestFrame - approachRows[0].frame_index >= 10
      && Math.abs(approachDelta) / (approachRows.reduce((sum, row) => sum + row.body_height_px, 0) / approachRows.length) >= 0.35
      && approachSteps.filter((step) => step * approachDelta > 0).length / approachSteps.length >= 0.7;
    const movingShotContext = (Number.isFinite(sway) && sway >= 0.18
      && Number.isFinite(loadingDurationMs) && loadingDurationMs >= 450) || approachTravel;
    if (movingShotContext) {
      const percent = Math.round((approachTravel ? Math.abs(approachDelta) /
        (approachRows.reduce((sum, row) => sum + row.body_height_px, 0) / approachRows.length) : sway) * 100);
      const evidenceStart = Math.max(0, approachTravel ? approachRows[0].frame_index
        : Number.isFinite(deepestFrame) ? deepestFrame : action.release_frame - 15);
      const contextReview = {
        code: "moving_shot_context",
        ruleId: null,
        title: "出手前身体在画面中有明显横移",
        detail: `第 ${displayFrame(evidenceStart)}～${displayFrame(action.release_frame)} 帧，骨盆横向活动范围约为画面中身高的 ${percent}%。这段横移要和收球脚步一起看，暂时保留原动作。`,
        frameIndex: action.release_frame,
        startFrame: evidenceStart,
        endFrame: action.release_frame,
      };
      return {
        available: true,
        headline: contextReview.title,
        strengths: [],
        reviews: [contextReview],
        drill: "先回看这段横移是否来自收球脚步；需要评价原地投篮动作时，请再上传一条站位更稳定、镜头固定的投篮。",
        primary: { ...contextReview, rule: null },
        impact: "横移可能来自收球脚步或站位调整。先回看这部分，再决定是否需要改。",
        ideal: "连着看收球和脚步，才能分清是在移动中出手，还是原地投篮时的站位调整。",
        screeningVersion: "experimental_single_shot_v1",
      };
    }
    if (["REAR_VIEW", "FRONT_VIEW"].includes(action.pose_view_context?.status)) {
      const front = action.pose_view_context.status === "FRONT_VIEW";
      const followPhase = action.phases?.find(phase => phase.key === "follow_through");
      const followStart = action.release_frame + 3, followEnd = Math.min(action.release_frame + 9, followPhase?.end_frame ?? Infinity);
      const visibleFollow = follow?.sample_count >= 3 && Number.isFinite(follow.wrist_above_shoulder_fraction)
        && Number.isFinite(followPhase?.start_frame) && Number.isFinite(followPhase?.end_frame) ? [{
          code: "view_follow_through", focusCode: "early_arm_drop", state: "observed", rule: null,
          title: follow.wrist_above_shoulder_fraction >= .75
            ? "拍到的随挥里，投篮手多在肩膀上方" : "拍到的随挥里，投篮手有几帧低于肩膀",
          detail: `第 ${displayFrame(followStart)}～${displayFrame(followEnd)} 帧的随挥里，看清了 ${follow.sample_count} 帧手臂，其中约 ${Math.round(follow.wrist_above_shoulder_fraction * 100)}% 的画面投篮手高于肩膀。手指用了多少力、球的后旋和命中影响，这段画面还看不出。`,
          frameIndex: followStart, startFrame: followStart, endFrame: followEnd,
        }] : [];
      const startFrame = Math.max(action.deepest_knee_bend?.frame_index ?? 0, action.release_frame - 15);
      const contextReview = {
        code: front ? "front_view_context" : "rear_view_context",
        ruleId: null,
        title: front ? "这次主要从正面看投篮" : "这次主要从背面看投篮",
        detail: `第 ${displayFrame(startFrame)}～${displayFrame(action.release_frame)} 帧能看到完整出手，机位${front ? "偏正面" : "偏背面"}。这次可以先看球离手和随挥；侧面动作顺序、肘部路径和身体前后倾斜可能不准确。`,
        frameIndex: action.release_frame,
        startFrame,
        endFrame: action.release_frame,
      };
      return {
        available: true,
        headline: contextReview.title,
        strengths: [],
        reviews: [contextReview, ...visibleFollow],
        drill: "这段可以回看球离手和随挥。想看清举球与起身的先后，下次从投篮手一侧固定拍摄。",
        primary: { ...contextReview, rule: null },
        impact: `${front ? "从正面" : "从背后"}拍摄时，手臂和身体容易重叠，举球与起身的细节会被挡住。`,
        ideal: "镜头放在投篮手一侧、与投篮方向大致垂直，更容易同时看清投篮手、肩膀、髋部和双腿。",
        screeningVersion: "experimental_single_shot_v1",
      };
    }
    if (ballLoading?.status === "FLAGGED" && ballLoading.classification === "early_ball_set_then_dip"
      && ballLoading.early_lift?.start_frame < ballLoading.early_lift?.end_frame
      && ballLoading.early_lift?.end_frame < ballLoading.continued_loading?.start_frame) {
      const lift = ballLoading.early_lift;
      const loading = ballLoading.continued_loading;
      reviews.push({
        code: "early_ball_set",
        ruleId: "CHAIN-03",
        title: "球举得太早，腿还在继续下沉",
        detail: `第 ${displayFrame(lift.start_frame)}～${displayFrame(lift.end_frame)} 帧，球先从胸前抬到额头附近；第 ${displayFrame(loading.start_frame)}～${displayFrame(loading.end_frame)} 帧，腿才继续下沉，球也跟着往下走；第 ${displayFrame(loading.end_frame + 1)}～${displayFrame(action.release_frame)} 帧，身体和球重新转为向上并完成出手。`,
        frameIndex: lift.end_frame,
        startFrame: lift.start_frame,
        endFrame: action.release_frame,
        stages: [
          {
            label: `第 ${displayFrame(lift.start_frame)}～${displayFrame(lift.end_frame)} 帧`,
            title: "球先举高了",
            detail: "腿还没有明显下沉，球已经从胸前抬到了额头附近。",
            startFrame: lift.start_frame,
            endFrame: lift.end_frame,
          },
          {
            label: `第 ${displayFrame(loading.start_frame)}～${displayFrame(loading.end_frame)} 帧`,
            title: "身体随后继续下沉",
            detail: "球已经在高位，膝盖才继续弯曲，球还跟着身体向下走了一段。",
            startFrame: loading.start_frame,
            endFrame: loading.end_frame,
          },
          {
            label: `第 ${displayFrame(loading.end_frame + 1)}～${displayFrame(action.release_frame)} 帧`,
            title: "重新向上完成出手",
            detail: "到达最低点后，身体和球才重新转为向上，手臂在最后一段快速伸展并完成离手。",
            startFrame: loading.end_frame + 1,
            endFrame: action.release_frame,
          },
        ],
      });
      if (ballLoading.head_path?.status === "FLAGGED") reviews.push({
        code: "ball_behind_head",
        ruleId: "PATH-02",
        title: "球在下沉时绕到了头部后方",
        detail: `第 ${displayFrame(ballLoading.head_path.start_frame)}～${displayFrame(ballLoading.head_path.end_frame)} 帧，球从面前移动到头部后方；随后出手时又向前返回，球路多了一次横向折返。`,
        frameIndex: ballLoading.head_path.furthest_frame,
        startFrame: ballLoading.head_path.start_frame,
        endFrame: action.release_frame,
      });
    }
    const loadingStart = action.series?.find((row) => Number.isFinite(row.torso_lean_deg));
    const loadingTorsoRows = (action.series || []).filter((row) => Number.isFinite(row.torso_lean_deg)
      && row.frame_index <= (action.deepest_knee_bend?.frame_index ?? action.release_frame));
    const peakLoadingLean = loadingTorsoRows.reduce((peak, row) => !peak || row.torso_lean_deg > peak.torso_lean_deg ? row : peak, null);
    const loadingLeanChange = loadingStart && peakLoadingLean ? peakLoadingLean.torso_lean_deg - loadingStart.torso_lean_deg : null;
    if (action.pose_view_context?.status === "SIDE_OR_FRONT" && Number.isFinite(loadingLeanChange) && loadingLeanChange >= 6) reviews.push({
      code: "loading_torso_lean",
      ruleId: "BAL-03",
      title: "下沉时上身偏离竖直方向增加",
      detail: `第 ${displayFrame(loadingStart.frame_index)}～${displayFrame(peakLoadingLean.frame_index)} 帧，上身与竖直方向的夹角增加约 ${Math.round(loadingLeanChange)}°。二维画面不能单独判断这是向前还是向后，因此这次只作为提醒。`,
      frameIndex: peakLoadingLean.frame_index,
      startFrame: loadingStart.frame_index,
      endFrame: peakLoadingLean.frame_index,
    });
    if (follow?.wrist_above_shoulder_fraction >= 0.75) strengths.push({ code: "follow_through_hold", title: "随挥保持得不错", detail: `出手后大部分时间，投篮手仍保持在肩膀上方。`, frameIndex: action.release_frame + 6, startFrame: action.phases?.find(phase => phase.key === "follow_through")?.start_frame ?? action.release_frame + 1, endFrame: action.phases?.find(phase => phase.key === "follow_through")?.end_frame ?? action.release_frame + 12 });
    else if (shootingArmSupported && follow && follow.wrist_above_shoulder_fraction < 0.5) reviews.push({ code: "early_arm_drop", ruleId: "REL-02", title: "出手后投篮手放下得有点早", detail: `出手后只有 ${Math.round(follow.wrist_above_shoulder_fraction * 100)}% 的画面里，投篮手还在肩膀上方。`, frameIndex: action.release_frame + 6 });
    const landing = action.landing_observation;
    if (landing?.status === "AVAILABLE" && landing.classification === "STABLE_IN_VISIBLE_WINDOW") strengths.push({
      code: "landing_stable",
      title: action.camera_motion?.status === "STABLE"
        ? "落地后的短时间比较稳定" : "落地后，身体在画面里的位置变化不大",
      startFrame: landing.landing_frame,
      endFrame: landing.stable_window_end_frame,
      detail: `第 ${displayFrame(landing.landing_frame)}～${displayFrame(landing.stable_window_end_frame)} 帧，落地后身体横向移动约为画面中身高的 ${Math.round(landing.post_contact_lateral_range_body_heights * 100)}%。${action.camera_motion?.status === "STABLE" ? "" : "镜头影响还不能排除，这里只描述画面位置，不判断真实落地稳定性。"}`,
      frameIndex: landing.landing_frame,
    });
    if (sway != null && sway <= 0.04) strengths.push({ code: "low_screen_horizontal_motion", title: "身体向侧面移动较少", detail: `从下沉到出手，身体横向移动约为画面中身高的 ${Math.round(sway * 100)}%。`, frameIndex: action.release_frame });
    else if (sway != null && sway > 0.08) reviews.push({ code: "screen_horizontal_motion", ruleId: null, title: "起身时身体在画面中水平移动", detail: `从下沉到出手，骨盆在画面中水平移动约为身高的 ${Math.round(sway * 100)}%。侧面机位可能是向篮筐前移，单凭这一条不能判断左右漂移或动作错误。`, frameIndex: action.release_frame });
    if (hasMeasuredKneeExtension(action) && gap != null && Math.abs(gap) <= 67) strengths.push({ code: "chain_timing_close", title: "腿部和投篮臂衔接得比较紧", detail: `两处主要伸展相隔 ${Math.abs(gap)} ms，在 30 帧视频中不超过约两帧。`, frameIndex: elbowPeak?.frame_index });
    else if (hasMeasuredKneeExtension(action) && gap != null && Math.abs(gap) > 100) reviews.push({ code: "chain_timing", ruleId: gap > 0 ? "CHAIN-01" : "CHAIN-02", title: "腿和投篮手的动作没有紧接在一起", detail: `腿和投篮手的主要伸展相隔约 ${Math.round(Math.abs(gap) / 33)} 帧。`, frameIndex: elbowPeak?.frame_index });
    if (torso != null && Math.abs(torso) > 10) reviews.push({ code: "torso_change", ruleId: "BAL-01", title: "出手前上身变化较大", detail: `从下沉最低点到出手，上身倾斜变化约 ${Math.round(Math.abs(torso))}°。`, frameIndex: action.release_frame });
    const pause = action.pre_release_motion_pause;
    if (pause?.status === "FLAGGED") reviews.push({
      code: "pre_release_pause",
      ruleId: "TEMPO-01",
      title: "出手前动作停了一下",
      detail: `第 ${displayFrame(pause.start_frame)}～${displayFrame(pause.end_frame)} 帧，身体、膝盖和投篮臂几乎同时停住，随后才重新向上完成出手。停顿约 ${pause.duration_ms} ms。`,
      frameIndex: pause.end_frame,
      startFrame: pause.start_frame,
      endFrame: action.release_frame,
    });
    const lateBall = action.late_ball_lift_sequence;
    if (lateBall?.status === "FLAGGED") reviews.push({
      code: "late_ball_lift",
      ruleId: "CHAIN-05",
      title: "身体已经向上，球随后才跟上",
      detail: `第 ${displayFrame(lateBall.start_frame)}～${displayFrame(lateBall.body_rise_frame)} 帧，身体已经明显起身，球相对身体还没有同步上升；到第 ${displayFrame(lateBall.ball_catch_up_frame)} 帧，球才快速抬高。`,
      frameIndex: lateBall.body_rise_frame,
      startFrame: lateBall.start_frame,
      endFrame: lateBall.ball_catch_up_frame,
    });
    const postElbow = action.post_release_elbow_extension;
    if (shootingArmSupported && postElbow?.status === "FLAGGED") reviews.push({
      code: "incomplete_arm_extension",
      ruleId: "REL-03",
      title: "球离手后投篮臂没有继续充分伸展",
      detail: `球离手时，投篮肘角度约为 ${Math.round(postElbow.release_angle_deg)}°，之后只继续伸展了约 ${Math.round(postElbow.continued_extension_deg)}°。这里只描述画面中看得到的手臂动作。`,
      frameIndex: postElbow.max_extension_frame,
      startFrame: action.release_frame,
      endFrame: postElbow.max_extension_frame,
    });
    const postDrift = action.post_release_lateral_drift;
    if (postDrift?.status === "FLAGGED" && Number(postDrift.body_heights) >= 0.25
      && action.camera_motion?.status !== "STABLE") reviews.push({
      code: "camera_movement_context", ruleId: null,
      title: action.camera_motion?.status === "MOVING"
        ? "镜头也在移动，这次不评身体实际位移" : "镜头稳定性还没确认，这次不评身体位移",
      detail: "身体在画面里的位置变了，镜头移动和人实际移动的部分还分不开。保持原动作，用固定机位再拍一次。",
      frameIndex: postDrift.end_frame, startFrame: postDrift.start_frame, endFrame: postDrift.end_frame,
    });
    if (postDrift?.status === "FLAGGED"
      && Number(postDrift.body_heights) >= 0.25
      && action.camera_motion?.status === "STABLE"
      && action.pose_view_context?.status === "SIDE_OR_FRONT") reviews.push({
      code: "post_release_drift",
      ruleId: "BAL-04",
      title: "出手后身体整体移动幅度较大",
      detail: `第 ${displayFrame(postDrift.start_frame)}～${displayFrame(postDrift.end_frame)} 帧，背景基本稳定，身体在画面中水平移动了约身高的 ${Math.round(postDrift.body_heights * 100)}%。先回看起跳和落点。这个机位还分不清前后与左右的移动，是否需要调整也要看投篮方式。`,
      frameIndex: postDrift.end_frame,
      startFrame: postDrift.start_frame,
      endFrame: postDrift.end_frame,
    });
    const ballPath = action.pre_release_ball_path;
    if (ballPath?.status === "FLAGGED" && ballLoading?.head_path?.status !== "FLAGGED") reviews.push({
      code: "ball_path_detour",
      ruleId: "PATH-03",
      title: "抬球路径出现了一次明显绕行",
      detail: `第 ${displayFrame(ballPath.start_frame)}～${displayFrame(ballPath.end_frame)} 帧，抬球路线出现明显弯折。第 ${displayFrame(ballPath.furthest_frame)} 帧偏离直接路线最多，距离约为画面中身高的 ${Math.round(ballPath.cross_track_deviation_body_heights * 100)}%。`,
      frameIndex: ballPath.furthest_frame,
      startFrame: ballPath.start_frame,
      endFrame: ballPath.end_frame,
    });
    const publishableSingleShotStatuses = new Set(["AVAILABLE_SINGLE", "PILOT_SINGLE"]);
    const enrichedReviews = reviews
      .map((item) => ({ ...item, rule: item.ruleId ? catalog?.ruleById(item.ruleId) : null }))
      .filter((item) => !item.rule || publishableSingleShotStatuses.has(item.rule.status));
    const primary = enrichedReviews[0];
    const drills = {
      camera_movement_context: "先保持原动作，用固定镜头拍清起跳到落地，再判断身体是否真的移动过多。",
      early_ball_set: "下一球先开始屈膝，再让球随着身体起身连续上升；球到额头附近后不要再往下走，直接伸臂出手。",
      early_arm_drop: "先自然完成出手，不用刻意定住手腕；同距离比较几球，再判断是否需要改。",
      screen_horizontal_motion: "下一球先保持相同机位，看看起跳和落地点是否沿相近方向；不用刻意消除自然的向前移动。",
      chain_timing: "下一球从下沉到伸臂一口气完成，中间不要等。",
      torso_change: "下一球保持胸口方向稳定，只让腿和投篮臂完成向上动作。",
      pre_release_pause: "下一球从最低点到球离手连续完成，不在中间停住；其他动作先不改。",
      late_ball_lift: "下一球身体开始向上时就让球同步上升，不等身体先起来再突然抬球。",
      incomplete_arm_extension: "试着自然送完出手，不用为了伸直而锁肘；和原动作比较几球。",
      post_release_drift: "从同一距离再拍几球，对照起跳和落地的位置。",
      ball_path_detour: "下一球让球从持球位置沿较直接的路线抬到出手点，先减少这次明显的横向绕行。",
      loading_torso_lean: "下一球下沉时保持上身自然稳定，不要为了压低重心额外折叠或后仰；其他动作先不改。",
    };
    const impacts = {
      early_ball_set: "这一球分成了先抬球、再下沉、最后重新向上出手三段。球在出手前先向上、再向下、最后再次向上，连续力量中间出现了方向变化。这样会增加每次重新启动球的难度，也容易让最后一段更依赖手臂。",
      early_arm_drop: "这一球的随挥较短，可以回看离手前手臂是否已经开始回收；球飞出后，手臂不会再改变它的初始方向。",
      camera_movement_context: "镜头会带动画面中的身体位置。固定机位后，才能看清人实际移动了多少。",
      screen_horizontal_motion: "这段视频只能确认画面中的水平位移，不能判断它是向篮筐前移还是身体左右漂移。",
      chain_timing: "这一球的腿和投篮手中间有等待，整个向上的动作不够连贯。",
      torso_change: "这一球出手前上身变化较大，出手位置和方向可能更难控制。斜着拍会让这个现象看起来更明显。",
      pre_release_pause: "这一球在主要向上动作中出现了短暂停顿，后半段需要重新启动，动作衔接会更难重复。",
      late_ball_lift: "这一球身体和球没有同时进入向上阶段，最后一段抬球更集中，容易增加投篮手临时调整的压力。",
      incomplete_arm_extension: "这一球离手后的手臂伸展较短，方向保持时间也较短；二维画面不能判断手指发力。",
      post_release_drift: "离手后身体继续向前移动。回想这球是否有意向前跳，再比较同距离的几球。",
      ball_path_detour: "这一球的抬球路线多了一次明显弯折，需要在更短时间内重新对准出手方向。",
      loading_torso_lean: "这一球下沉时，上身偏离竖直方向的幅度有所增加。二维视频只能描述画面中的倾斜变化，不能单独判断前后方向或证明它影响命中。",
    };
    const ideals = {
      early_ball_set: "更连贯的顺序是：身体开始屈膝时，球仍在胸前到下巴附近；接近最低点时，球和身体一起连续向上；球到额头附近后继续朝篮筐方向伸展，不再向下回落，也不再绕到头后。",
      pre_release_pause: "较连贯的动作会从最低点持续向上到球离手，身体和投篮臂之间没有同时停住再重新启动的空档。",
      late_ball_lift: "身体从最低点起身时，球也应跟着身体连续上升，让腿部、上身和投篮臂的动作接在一起。",
      incomplete_arm_extension: "球离手后，投篮肘继续自然伸展，手腕保持在肩膀上方；具体角度会随机位和投篮方式变化。",
      post_release_drift: "身体可以自然向篮筐方向移动，但离手后的整体移动应当可控；固定机位下继续比较起跳、离手和落点，判断这种大幅前送是否每球重复。",
      ball_path_detour: "抬球路线应相对身体保持连续，减少不必要的横向折返；具体路线允许随个人动作风格变化。",
    };
    const fallback = {
      code: "maintain",
      ruleId: null,
      title: "这球的动作衔接比较连贯",
      detail: strengths[0] ? `${strengths[0].title}：${strengths[0].detail}` : "看清的身体动作、出手和随挥能连起来，先保持现在的节奏。",
      frameIndex: action.release_frame,
    };
    const selected = primary || fallback;
    const primaryWithRule = { ...selected, rule: selected.ruleId ? catalog?.ruleById(selected.ruleId) : selected.rule || null };
    return {
      available: true,
      headline: primary ? primary.title : "这球的动作衔接比较连贯",
      strengths,
      reviews: enrichedReviews.length ? enrichedReviews : [{ title: fallback.title, detail: fallback.detail, frameIndex: action.release_frame }],
      drill: primary ? drills[primary.code] || "下一球只调整画面中最明显的一点，其他动作保持不变。" : "下一球照现在的节奏完成，出手后继续把投篮手留在上方。",
      primary: primaryWithRule,
      impact: primary ? impacts[primary.code] || "先回看这段动作，它对命中的影响需要多次试投来比较。" : "保持现在的动作，再看看同一距离的几次投篮。",
      ideal: primary ? ideals[primary.code] || null : null,
      screeningVersion: "experimental_single_shot_v1",
    };
  }

  function coordinationV2Plan(action, identityConfirmed = true) {
    if (!identityConfirmed || action?.release_event_status === "UNVERIFIED_FALLBACK") {
      const rows = (action?.series || []).filter((row) => Number.isFinite(row.frame_index)
        && Number.isFinite(row.torso_lean_deg) && Number.isFinite(row.knee_angle_deg));
      const ambiguousShooter = /多名球员|投手不唯一/.test(action?.reason || "");
      const base = {
        available: false, version: "coordination_v2.0", status: "WITHHELD",
        headline: ambiguousShooter ? "出手时没能认准正在投篮的人" : "球离手的过程还没看清",
        primary: null,
        reviews: [{ title: "这次没看清的地方", detail: ambiguousShooter
          ? "几个人靠得较近，没能连续认准这次投篮的人，因此暂不评价动作。"
          : "没能连续看清投篮者、篮球和离手，暂时不能判断它们的先后。" }],
        strengths: [], drill: ambiguousShooter ? "尽量让投篮者单独入镜，从侧面拍全准备到落地。" : null,
        impact: "要比较身体起身和举球的先后，需要先看清同一次投篮的完整过程。",
        ideal: null,
        comparison: { legacyCode: null, v2Code: null, changed: false },
      };
      if (action?.status !== "AVAILABLE" || rows.length < 12) return base;
      if (action.pose_identity_continuity?.status === "UNSTABLE") return {
        ...base,
        headline: "中间一段没能连续跟住投篮者",
        reviews: [{ title: "这段没能接起来的画面", detail: `第 ${displayFrame(action.pose_identity_continuity.start_frame)}～${displayFrame(action.pose_identity_continuity.end_frame)} 帧，${poseContinuityReason(action.pose_identity_continuity)}；前后身体位置还没能对应起来。`, frameIndex: action.pose_identity_continuity.end_frame }],
      };
      if (ambiguousShooter) return base;
      if (Number.isFinite(action.subject_height_frame_fraction)
        && action.subject_height_frame_fraction < 0.16) return {
        ...base,
        headline: "人物在画面里太小，还看不清动作细节",
        reviews: [{ title: "关节和手部看不清", detail: `投手身高只占画面高度约 ${Math.round(action.subject_height_frame_fraction * 100)}%，不足以稳定测量姿态。`, frameIndex: null }],
      };
      const deepestFrame = action.deepest_knee_bend?.frame_index;
      const deepest = Number.isFinite(deepestFrame)
        ? rows.find((row) => row.frame_index === deepestFrame)
          || rows.reduce((nearest, row) => Math.abs(row.frame_index - deepestFrame) < Math.abs(nearest.frame_index - deepestFrame) ? row : nearest)
        : null;
      if (!deepest) return base;
      const preparation = action.high_hand_preparation;
      if (preparation?.status === "OBSERVED") {
        const primary = {
          code: "high_hand_preparation", rule: null,
          title: "手举高后，膝盖还弯着等了一会儿",
          detail: `第 ${displayFrame(preparation.start_frame)}～${displayFrame(preparation.end_frame)} 帧，双手保持在肩膀上方，膝盖仍弯着；到第 ${displayFrame(preparation.extension_frame)} 帧，膝部才有较明显的伸展。球什么时候离手，这段画面还没看清。`,
          frameIndex: preparation.end_frame, startFrame: preparation.start_frame,
          endFrame: preparation.extension_frame,
        };
        return {
          ...base, available: true, status: "POSE_ONLY", headline: primary.title,
          primary, reviews: [primary],
          drill: "如果自己也觉得这段卡，近距离试着让举手和起身连起来。",
          impact: "这段等待可能让你觉得卡，也可能是习惯的出手节奏。试过以后，看哪种更顺手、进球表现更好，再决定是否调整。",
        };
      }
      const fullTrack = (action.pose_track || []).filter((item) =>
        !item.pose?.identity_break && !item.pose?.identity_ambiguous
        && item.pose?.person_count === 1 && Array.isArray(item.pose?.keypoints)
        && item.pose.keypoints.length >= 17 && Array.isArray(item.pose?.confidence));
      const angleAt = (points, hip, knee, ankle) => {
        const u = [points[hip][0] - points[knee][0], points[hip][1] - points[knee][1]];
        const v = [points[ankle][0] - points[knee][0], points[ankle][1] - points[knee][1]];
        const length = Math.hypot(...u) * Math.hypot(...v);
        return length ? Math.acos(Math.max(-1, Math.min(1, (u[0] * v[0] + u[1] * v[1]) / length))) * 180 / Math.PI : null;
      };
      const bodyRows = fullTrack.map((item) => {
        const { keypoints, confidence } = item.pose;
        const joints = [5, 6, 9, 10, 11, 12, 13, 14, 15, 16];
        if (joints.some((index) => !Array.isArray(keypoints[index]) || confidence[index] < .25)) return null;
        const knees = [angleAt(keypoints, 11, 13, 15), angleAt(keypoints, 12, 14, 16)];
        if (knees.some((value) => !Number.isFinite(value))) return null;
        return {
          frame: item.frame_index,
          knee: (knees[0] + knees[1]) / 2,
          handsHigh: keypoints[9][1] < keypoints[5][1] && keypoints[10][1] < keypoints[6][1],
        };
      }).filter(Boolean);
      if (bodyRows.length >= 12) {
        const liftIndex = bodyRows.findIndex((row, index) => index >= 3 && row.handsHigh
          && bodyRows[index - 1].handsHigh && bodyRows[index - 2].handsHigh
          && !bodyRows[index - 3].handsHigh
          && row.frame - bodyRows[index - 1].frame === 1
          && bodyRows[index - 1].frame - bodyRows[index - 2].frame === 1
          && bodyRows[index - 2].frame - bodyRows[index - 3].frame === 1);
        if (liftIndex >= 2) {
          const lift = bodyRows[liftIndex - 2];
          const before = bodyRows.slice(0, liftIndex + 1);
          const dip = before.reduce((best, row) => row.knee < best.knee ? row : best);
          const earlyLift = lift.frame - bodyRows[0].frame <= 6;
          const kneeDrop = bodyRows.slice(0, Math.min(5, before.length)).reduce((sum, row) => sum + row.knee, 0)
            / Math.min(5, before.length) - dip.knee;
          const title = earlyLift ? "开头已屈膝，随后很快抬手"
            : kneeDrop >= 15 ? "先屈膝，再把双手举起" : "双手从肩下举到肩上";
          const primary = {
            code: "pose_only_body_sequence", rule: null, title,
            detail: `第 ${displayFrame(dip.frame)} 帧膝盖弯曲；到第 ${displayFrame(lift.frame)} 帧，双手举到肩膀上方。这里描述身体动作，篮球何时离手还没确认。`,
            frameIndex: lift.frame, dipFrame: dip.frame, liftFrame: lift.frame,
            startFrame: Math.max(bodyRows[0].frame, dip.frame - 8), endFrame: lift.frame + 2,
          };
          return {
            ...base, available: true, status: "POSE_ONLY", headline: title,
            primary, reviews: [primary],
            drill: earlyLift ? "下一球把准备和举手连续拍全，试着保持相同节奏。"
              : "下一球保持这段屈膝到举手的节奏，连续拍几球比较是否一致。",
            impact: "这段能看清身体的准备和举手顺序；球的离手、出手角度和腿手时差还需要单独确认。",
          };
        }
      }
      const loadingStart = action.phases?.find((phase) => phase.key === "loading")?.start_frame;
      const start = Number.isFinite(loadingStart) ? loadingStart : rows[0].frame_index;
      const lean = Math.round(deepest.torso_lean_deg * 10) / 10;
      const primary = {
        code: "pose_only_observation",
        title: lean < 6 ? "下沉时上身接近竖直" : "下沉时上身在画面中有倾斜",
        detail: `第 ${displayFrame(deepest.frame_index)} 帧膝部最弯时，肩髋连线相对画面竖直方向约偏 ${lean}°。球离手的过程还没看清，这个角度也解释不了发力和命中。`,
        frameIndex: deepest.frame_index,
        startFrame: start,
        endFrame: deepest.frame_index,
        rule: null,
      };
      return {
        available: true, version: "coordination_v2.0", status: "POSE_ONLY",
        headline: primary.title, primary, reviews: [primary], strengths: [],
        supportingResults: [],
        drill: "保持原动作，再拍几次同一距离的投篮。",
        impact: "这次只能看清上身在画面里的倾斜。要不要调整，还需要结合教练观察和多次投篮的表现。",
        ideal: null,
        comparison: { legacyCode: null, v2Code: primary.code, changed: true },
      };
    }
    if (action?.release_track_consistency?.status === "UNSTABLE") return {
      available: false, version: "coordination_v2.0", status: "WITHHELD",
      headline: "球离手后的跟踪出了错，这次先不判断动作",
      primary: null, reviews: [{ title: "球离手这段没跟准", detail: "球已经离手，标出的球位却回到了手边。这段跟踪有误，先保留原动作。" }],
      strengths: [], drill: null, impact: null, ideal: null,
      comparison: { legacyCode: null, v2Code: null, changed: false },
    };
    const legacy = coachPlan(action);
    if (!legacy.available || ["moving_shot_context", "rear_view_context", "front_view_context", "timing_context", "camera_movement_context"].includes(legacy.primary?.code)) return {
      ...legacy,
      version: "coordination_v2.0",
      status: legacy.available ? "CONTEXT_ONLY" : "WITHHELD",
      comparison: { legacyCode: legacy.primary?.code || null, v2Code: legacy.primary?.code || null, changed: false },
    };

    const facts = action.coordination_v2 || {};
    const phases = facts.phases || action.phases || [];
    const phase = (key) => phases.find((item) => item.key === key);
    const loading = phase("loading");
    const release = Number(action.release_frame);
    const candidates = [];
    const add = (candidate) => candidates.push({ ...candidate, rule: candidate.ruleId ? catalog?.ruleById(candidate.ruleId) : null });
    const ballLoading = action.ball_loading_sequence;
    if (ballLoading?.status === "FLAGGED" && ballLoading.classification === "early_ball_set_then_dip"
      && ballLoading.early_lift?.start_frame < ballLoading.early_lift?.end_frame
      && ballLoading.early_lift?.end_frame < ballLoading.continued_loading?.start_frame) add({
      code: "coordination_ball_reversal",
      focusCode: "early_ball_set",
      ruleId: "CHAIN-03",
      score: 10 + Math.min(2, Number(ballLoading.continued_loading?.ball_downward_return_body_heights || 0) / 0.08),
      title: "球举起来后，又落下去一次",
      detail: `第 ${displayFrame(ballLoading.early_lift.start_frame)}～${displayFrame(ballLoading.early_lift.end_frame)} 帧先举球，第 ${displayFrame(ballLoading.continued_loading.start_frame)}～${displayFrame(ballLoading.continued_loading.end_frame)} 帧继续下蹲，球也跟着回落；之后才重新举球，离手约在${releaseFrameRange(action).replace(/^约/, "")}。值得留意的是出手前这次举起又回落的动作。`,
      frameIndex: ballLoading.early_lift.end_frame,
      startFrame: ballLoading.early_lift.start_frame,
      endFrame: release,
      cue: "下一球先完成下沉，再让身体起身、抬球和伸臂连续向上；球开始上升后不要再跟着身体往下走。",
      impact: "这次只确认了球与身体的方向变化；它会增加最后一段重新启动和对齐的任务，但不能单凭这一球证明命中影响。",
      ideal: "较连贯的动作会把下沉蓄力、身体起身、球上升、伸臂离手接成一个方向连续的过程。",
    });
    const earlyHands = action.early_hand_set_sequence;
    if (earlyHands?.status === "FLAGGED") add({
      code: "coordination_early_hand_set",
      focusCode: "early_ball_set",
      ruleId: "CHAIN-03",
      score: 13,
      title: "手举高后，身体还在下蹲",
      detail: `第 ${displayFrame(earlyHands.high_set_start_frame)}～${displayFrame(earlyHands.high_set_end_frame)} 帧，双手已经保持在肩膀上方；之后膝部仍继续弯曲约 ${Math.round(earlyHands.knee_bend_deg)}°，直到第 ${displayFrame(earlyHands.continued_loading_end_frame)} 帧才到最低点。`,
      frameIndex: earlyHands.high_set_end_frame,
      startFrame: earlyHands.high_set_start_frame,
      endFrame: earlyHands.continued_loading_end_frame,
      cue: "下一球先让身体开始下沉，再让举球和起身连着完成；不用刻意等到最低点才举球。",
      impact: "这次确认了手部先到高位、身体随后继续下沉；回看手举高后膝盖继续弯曲的那一段。",
      ideal: "下沉开始后再把球往上带，起身到出手尽量不断开；不要求每个关节在同一帧动作。",
    });
    const pause = action.pre_release_motion_pause;
    const deepestRow = (action.series || []).find((row) => row.frame_index === action.deepest_knee_bend?.frame_index);
    const pauseStartRow = (action.series || []).find((row) => row.frame_index === pause?.start_frame);
    const pauseScale = deepestRow?.body_height_px || pauseStartRow?.body_height_px;
    const pauseAfterDrive = Number.isFinite(pause?.start_frame)
      && pause.start_frame >= action.deepest_knee_bend?.frame_index + 3
      && ((Number.isFinite(pauseScale) && pauseScale > 0
        && Number.isFinite(deepestRow?.pelvis_y_px) && Number.isFinite(pauseStartRow?.pelvis_y_px)
        && (deepestRow.pelvis_y_px - pauseStartRow.pelvis_y_px) / pauseScale >= 0.03)
        || (Number.isFinite(deepestRow?.knee_angle_deg) && Number.isFinite(pauseStartRow?.knee_angle_deg)
          && pauseStartRow.knee_angle_deg - deepestRow.knee_angle_deg >= 5));
    if (pause?.status === "FLAGGED" && pauseAfterDrive) add({
      code: "coordination_pause",
      focusCode: "pre_release_pause",
      ruleId: "TEMPO-01",
      score: 9 + Math.min(2, Number(pause.duration_ms || 0) / 200),
      title: "起身到出手，中间停了一下",
      detail: `第 ${displayFrame(pause.start_frame)}～${displayFrame(pause.end_frame)} 帧，骨盆、膝盖和投篮臂同时接近静止，随后才重新向上；球离手约在${releaseFrameRange(action).replace(/^约/, "")}。`,
      frameIndex: pause.end_frame,
      startFrame: pause.start_frame,
      endFrame: release,
      cue: "下一球从最低点到离手一口气完成，不在身体起身和伸臂之间等待。",
      impact: "本次画面确认了动作停住后重新启动；是否影响命中仍需同类投篮结果支持。",
      ideal: "较连贯的向上阶段会让骨盆上升、腿部伸展、抬球和伸臂保持重叠，不出现全身同时停住的空档。",
    });
    const lateBall = action.late_ball_lift_sequence;
    if (lateBall?.status === "FLAGGED") add({
      code: "coordination_late_ball",
      focusCode: "late_ball_lift",
      ruleId: "CHAIN-05",
      score: 8 + Math.min(2, Number(lateBall.later_ball_lift_body_heights || 0) / 0.1),
      title: "身体先起身，篮球随后才追上",
      detail: `第 ${displayFrame(lateBall.start_frame)}～${displayFrame(lateBall.body_rise_frame)} 帧身体已经上升，但球相对身体还没有同步抬高；到第 ${displayFrame(lateBall.ball_catch_up_frame)} 帧，球才集中上升。`,
      frameIndex: lateBall.body_rise_frame,
      startFrame: lateBall.start_frame,
      endFrame: lateBall.ball_catch_up_frame,
      cue: "下一球身体从最低点起身时就让球同步向上，减少最后一段突然抬球。",
      impact: "球晚一步跟上，最后的举球会更集中，可能让出手仓促。实际发力和命中影响还需要进一步观察。",
      ideal: "身体从最低点向上时，球也随身体连续上升，让腿、躯干和投篮臂的动作彼此重叠。",
    });

    const projectionMetricsAllowed = action.pose_view_context?.status === "SIDE_OR_FRONT";
    const primary = candidates.sort((a, b) => b.score - a.score)[0] || null;
    const coordination = facts.metrics || {};
    const observedMetrics = [
      coordination.pelvis_vertical_motion?.status?.startsWith("OBSERVED") ? "骨盆垂直变化" : null,
      projectionMetricsAllowed && coordination.hip_activity_range?.status?.startsWith("OBSERVED") ? "髋部二维活动范围" : null,
      projectionMetricsAllowed && coordination.stance_width?.status?.startsWith("OBSERVED") ? "双脚间画面距离" : null,
      action.follow_through_arm_evidence ? "随挥" : null,
      action.landing_observation?.status === "AVAILABLE" ? "落地短窗口" : null,
      earlyHands ? "双手与下沉顺序" : null,
    ].filter(Boolean);
    const fallback = {
      code: "coordination_continuous",
      focusCode: "maintain",
      title: "这球的动作衔接比较连贯",
      detail: "看清的身体动作和举球能接上，没有明显停顿。练习类型和腿部怎样发力，还需要另外了解。",
      frameIndex: release,
      startFrame: loading?.start_frame ?? Math.max(0, release - 15),
      endFrame: action.landing_observation?.stable_window_end_frame ?? Math.min(release + 15, phase("follow_through")?.end_frame ?? release + 15),
      cue: "保持现在的出手节奏，再看看接下来几球能否同样连贯。",
      impact: "看清的起身和举球衔接连贯。手指触球、拨腕和球的旋转，这段视频还看不清。",
      ideal: "保持现在连贯的出手节奏。",
      rule: null,
    };
    const ballFramesBeforeRelease = (action.series || []).filter((row) => row.frame_index <= release
      && Number.isFinite(row.ball_y_px)).length;
    const loadingWindowCollapsed = Number.isFinite(loading?.start_frame) && loading.end_frame === loading.start_frame
      && Number(action.deepest_knee_bend?.angle_deg) >= 165 && ballFramesBeforeRelease >= 8;
    const littleVisibleKneeLoading = !loadingWindowCollapsed && ballFramesBeforeRelease >= 8
      && Number(action.deepest_knee_bend?.angle_deg) >= 165
      && Number(action.loading_to_release_motion?.knee_extension_deg) < 12;
    const partial = {
      code: "coordination_evidence_incomplete",
      focusCode: "maintain",
      title: loadingWindowCollapsed ? "看到了抬球，但没拍到可比较的下沉段"
        : littleVisibleKneeLoading ? "看到了抬球，腿部变化太小，暂不比较腿手顺序"
          : "身体动作能看清，举球这段还不完整",
      detail: loadingWindowCollapsed
        ? `第 ${displayFrame(loading.start_frame)}～${displayFrame(release)} 帧能跟到篮球。腿部下沉只拍到起始帧，需要补全这一段才能比较腿和抬球的先后。`
        : littleVisibleKneeLoading
          ? `出手前能跟到篮球，膝部下沉和伸展的变化较小。现有画面还分不清腿和投篮臂的先后，建议补拍一段下沉更清楚的视频。`
        : `下蹲和起身能看清，举球时球和手的位置还有缺失。第 ${displayFrame(release)} 帧前，举球有没有跟上身体，还看不准。`,
      frameIndex: release,
      startFrame: loading?.start_frame ?? Math.max(0, release - 15),
      endFrame: release,
      cue: loadingWindowCollapsed
        ? "保持原动作，下次从屈膝前开始拍，把举球到出手完整录下来。"
        : littleVisibleKneeLoading
          ? "保持原动作，下次把腿部拍得更清楚，从准备一直录到出手。"
        : "保持原动作，补拍举球到出手这段，让篮球和全身一直留在画面里。",
      impact: "关键动作还没看清，先补全画面再判断。",
      ideal: null,
      rule: null,
    };
    const orderObserved = [ballLoading, earlyHands, lateBall]
      .every((fact) => ["OBSERVED", "FLAGGED"].includes(fact?.status));
    const v2LegacyDuplicates = new Set(["early_ball_set", "pre_release_pause", "late_ball_lift"]);
    const projectionSensitive = new Set([
      "loading_torso_lean", "chain_timing", "torso_change", "incomplete_arm_extension",
      "screen_horizontal_motion", "post_release_drift", "landing_stable",
      "low_screen_horizontal_motion", "chain_timing_close",
    ]);
    const standardSideView = action.pose_view_context?.status === "SIDE_OR_FRONT";
    const eligibleLegacyReviews = (legacy.reviews || []).filter((item) => standardSideView || !projectionSensitive.has(item.code));
    const activeSingleShotStatuses = new Set(["AVAILABLE_SINGLE", "PILOT_SINGLE"]);
    const eligibleLegacyFindings = eligibleLegacyReviews.filter((item) =>
      item.rule && activeSingleShotStatuses.has(item.rule.status));
    const promotedBodyControlFinding = eligibleLegacyFindings.find((item) => item.code === "post_release_drift");
    const legacyFinding = promotedBodyControlFinding ? {
      ...promotedBodyControlFinding,
      cue: "从同一距离再拍几球，对照起跳和落地的位置。",
      impact: "离手后身体继续向前移动。回想这球是否有意向前跳，再比较同距离的几球。",
      ideal: "身体可以自然向篮筐方向移动，但离手后的整体移动应当可控；固定机位下继续比较起跳、离手和落点，判断这种大幅前送是否每球重复。",
    } : null;
    const armObservation = eligibleLegacyFindings.find(item =>
      ["early_arm_drop", "incomplete_arm_extension"].includes(item.code));
    const localArmObservation = armObservation ? {
      ...armObservation,
      title: armObservation.code === "early_arm_drop" ? "球离手后，投篮手多在肩膀以下" : "离手后，投篮臂仍保持弯曲",
      cue: "试着自然送完出手，再和原动作比较几球；不用刻意锁肘或定住手腕。",
      impact: "先连着看离手前后的手臂动作，再比较同距离几球的手感和进球。力量和命中影响还需另行验证。",
      startFrame: armObservation.startFrame ?? phase("follow_through")?.start_frame ?? release + 1,
      endFrame: armObservation.endFrame ?? phase("follow_through")?.end_frame ?? release + 12,
    } : null;
    const torsoObservation = eligibleLegacyFindings.find(item =>
      ["loading_torso_lean", "torso_change"].includes(item.code));
    const localObservation = torsoObservation ? {
      ...torsoObservation,
      title: torsoObservation.code === "loading_torso_lean"
        ? "下蹲时，上身比准备时更斜" : "起身到出手，上身倾斜有明显变化",
      cue: "保持原动作，用同样机位再拍几球，看看这种变化是否重复出现。",
      impact: "这个机位能看出倾斜幅度的变化，前后方向还看不清。若自己觉得费力，可结合距离和教练意见，继续观察起身与举球是否顺畅。",
      startFrame: torsoObservation.startFrame ?? action.deepest_knee_bend?.frame_index,
      endFrame: torsoObservation.endFrame ?? release,
    } : null;
    const selected = primary || legacyFinding || localArmObservation || localObservation || (orderObserved ? fallback : partial);
    const findingCodes = new Set(eligibleLegacyFindings.map((item) => item.code));
    const descriptiveObservations = eligibleLegacyReviews
      .filter((item) => item.code && item.code !== "maintain" && !item.rule
        && !(item.code === "screen_horizontal_motion" && findingCodes.has("post_release_drift")))
      .map((item) => ({ ...item, state: "observed" }));
    const eligibleStrengths = (legacy.strengths || []).filter((item) => standardSideView || !projectionSensitive.has(item.code));
    const coreChecks = [
      [ballLoading, "举球和下蹲是否连贯", "球举起来后，没有明显再跟着身体落下去。", "举球后没有明显回落"],
      [earlyHands, "举手和下蹲的先后", "没有看到双手先举高、身体还继续明显下蹲。", "没有明显先举手再下蹲"],
      [pause, "起身到出手是否停顿", "起身到出手，没有看到身体和投篮臂一起停住。", "起身到出手没有明显停顿"],
      [lateBall, "举球有没有跟上起身", "没有看到身体先起来、球到最后才跟上的情况。", "起身时，举球没明显慢一拍"],
    ].filter(([fact]) => fact?.status !== "FLAGGED");
    const observedCoreChecks = coreChecks.filter(([fact]) => fact?.status === "OBSERVED");
    const withheldCoreChecks = coreChecks.filter(([fact]) => fact?.status !== "OBSERVED");
    const coreResults = [
      ...(observedCoreChecks.length ? [{
        state: "observed",
        code: "coordination_checks",
        focusCode: "chain_timing",
        frameIndex: release,
        startFrame: phase("upward_drive")?.start_frame ?? loading?.end_frame,
        endFrame: release,
        title: observedCoreChecks.map(([, , , sentence]) => sentence).join("；"),
        detail: observedCoreChecks.map(([, , detail]) => detail).join(" "),
      }] : []),
      ...withheldCoreChecks.map(([, title]) => ({
        state: "withheld",
        title,
        detail: "这段动作还没看清，补全对应画面后再判断。",
      })),
    ];
    const supportingResults = [
      ...(action.shooting_side_reliability?.status !== "SUPPORTED"
        && (action.post_release_elbow_extension?.status === "FLAGGED"
          || action.follow_through_arm_evidence?.wrist_above_shoulder_fraction < .5) ? [{
        state: "withheld", code: "shooting_arm_uncertain",
        title: "投篮手的动作还没看清",
        detail: "出手时没分清投篮手和辅助手，伸臂和收手暂时判断不了。",
      }] : []),
      ...eligibleLegacyFindings
        .filter((item) => item.code && item.code !== selected.code
          && item.code !== "maintain" && !v2LegacyDuplicates.has(item.code))
        .map((item) => ({ ...item, state: "finding" })),
      ...descriptiveObservations,
      ...coreResults,
      ...eligibleStrengths.map((item) => ({ ...item, state: "observed" })),
    ];
    return {
      available: true,
      version: "coordination_v2.0",
      status: primary || legacyFinding ? "PILOT_FINDING" : localArmObservation || localObservation ? "SINGLE_OBSERVATION"
        : orderObserved ? "NO_SUPPORTED_ISSUE" : "PARTIAL_EVIDENCE",
      headline: selected.title,
      primary: selected,
      reviews: candidates.length ? candidates : [selected],
      strengths: eligibleStrengths,
      supportingResults,
      drill: selected.cue,
      impact: selected.impact,
      ideal: selected.ideal,
      phases,
      observedMetrics,
      comparison: {
        legacyCode: legacy.primary?.code || null,
        v2Code: selected.code,
        changed: (legacy.primary?.code || null) !== (selected.focusCode || selected.code),
        legacyTitle: legacy.primary?.title || null,
        v2Title: selected.title,
      },
      screeningVersion: "coordination_v2.0_parallel_pilot",
    };
  }

  const userContextOptions = {
    shot_distance: { UNKNOWN: "不确定", MID_RANGE: "中距离", THREE_POINT: "三分" },
    concern: {
      UNSPECIFIED: "还没说明",
      CHECK_ONLY: "没明显不舒服，只想检查",
      CONSISTENCY: "命中不稳定",
      RANGE: "投不远 / 感觉费力",
      DIRECTION: "左右方向不稳",
      COMFORT: "动作感觉别扭",
    },
  };

  function normalizeUserContext(value = {}) {
    const normalize = (field, fallback) => {
      const requested = typeof value?.[field] === "object" ? value[field].code : value?.[field];
      const code = Object.hasOwn(userContextOptions[field], requested) ? requested : fallback;
      return { code, label: userContextOptions[field][code] };
    };
    return {
      shot_distance: normalize("shot_distance", "UNKNOWN"),
      concern: normalize("concern", "UNSPECIFIED"),
    };
  }

  function userContextSummary(value = {}) {
    const context = normalizeUserContext(value);
    return `${context.shot_distance.code === "UNKNOWN" ? "距离不确定" : context.shot_distance.label} · ${context.concern.code === "UNSPECIFIED" ? "先看整体动作" : context.concern.label}`;
  }

  function userContextGuidance(value = {}) {
    const context = normalizeUserContext(value);
    if (["CONSISTENCY", "DIRECTION"].includes(context.concern.code)) {
      return "想看出手是否稳定、经常偏向哪边，需要同距离、同机位的多次投篮。";
    }
    if (context.concern.code === "RANGE") {
      return "回看起身到出手这段。同距离再投几球，记下哪几球觉得费力。";
    }
    if (context.concern.code === "COMFORT") {
      return "先对照画面找找哪一段别扭。疼痛原因需要线下评估，出现疼痛请停止训练。";
    }
    if (context.concern.code === "CHECK_ONLY") {
      return "动作顺手、画面里也没有明显问题时，继续保持。";
    }
    return "告诉我们投篮距离和自己的感受，建议会更贴近这次练习。";
  }

  function buildCoachEvidencePackage(report, action, plan, userContext = {}) {
    if (!action || !plan) return null;
    const facts = [];
    const userVisibleValue = (value, key = "") => {
      if (Array.isArray(value)) return value.map((item) => userVisibleValue(item));
      if (value && typeof value === "object") return Object.fromEntries(
        Object.entries(value).map(([childKey, childValue]) => [childKey, userVisibleValue(childValue, childKey)]),
      );
      return Number.isFinite(value) && (key === "frame" || key === "frame_index" || key.endsWith("_frame"))
        ? value + 1 : value;
    };
    const addFact = (id, status, value, evidenceFrames = []) => {
      if (value == null) return;
      facts.push({
        id,
        status,
        value: userVisibleValue(value),
        evidence_frames: evidenceFrames.filter(Number.isFinite).map((frame) => frame + 1),
      });
    };
    addFact("release_event", action.release_event_status || "OBSERVED", {
      frame: action.release_frame,
      source: report?.release_fusion?.final_source || null,
    }, [action.release_frame]);
    addFact("capture_context", "OBSERVED", {
      fps: report?.metadata?.fps ?? null,
      timing_status: action.timing_quality?.status || report?.timing_quality?.status || "UNKNOWN",
      pose_view: action.pose_view_context?.status || "UNCERTAIN",
      ball_identity: ballIdentityStatus(report?.p_eye, action),
      trajectory_ready: Boolean(report?.ball_trajectory_quality?.flight_trajectory_ready),
    });
    addFact("deepest_loading", action.deepest_knee_bend ? "OBSERVED_2D_PROXY" : "WITHHELD", action.deepest_knee_bend,
      [action.deepest_knee_bend?.frame_index]);
    if (hasMeasuredKneeExtension(action)) addFact("knee_extension_peak", "OBSERVED_2D_PROXY", action.peak_knee_extension,
      [action.peak_knee_extension?.frame_index]);
    addFact("elbow_extension_peak", action.peak_elbow_extension ? "OBSERVED_2D_PROXY" : "WITHHELD", action.peak_elbow_extension,
      [action.peak_elbow_extension?.frame_index]);
    if (action.timing_quality?.supports_physical_timing !== false
      && hasMeasuredKneeExtension(action) && Number.isFinite(action.knee_to_elbow_peak_ms)) addFact("knee_elbow_peak_gap", "OBSERVED_2D_PROXY", {
      value: action.knee_to_elbow_peak_ms,
      unit: "ms",
    }, [action.peak_knee_extension?.frame_index, action.peak_elbow_extension?.frame_index]);
    addFact("pelvis_apex", action.pelvis_apex ? "OBSERVED_2D_PROXY" : "WITHHELD", action.pelvis_apex,
      [action.pelvis_apex?.frame_index]);
    addFact("follow_through", action.follow_through_arm_evidence ? "OBSERVED_2D_PROXY" : "WITHHELD", action.follow_through_arm_evidence);
    addFact("loading_to_release_motion", action.loading_to_release_motion ? "OBSERVED_2D_PROXY" : "WITHHELD", action.loading_to_release_motion);
    addFact("pelvis_sway", Number.isFinite(action.loading_to_release_pelvis_sway_body_heights) ? "OBSERVED_2D_PROXY" : "WITHHELD", {
      value: action.loading_to_release_pelvis_sway_body_heights,
      unit: "body_heights",
    });
    addFact("torso_lean_change", Number.isFinite(action.loading_to_release_torso_lean_change_deg) ? "OBSERVED_2D_PROXY" : "WITHHELD", {
      value: action.loading_to_release_torso_lean_change_deg,
      unit: "deg",
    });
    const observations = [
      ["ball_loading_sequence", action.ball_loading_sequence],
      ["early_hand_set_sequence", action.early_hand_set_sequence],
      ["pre_release_motion_pause", action.pre_release_motion_pause],
      ["late_ball_lift_sequence", action.late_ball_lift_sequence],
      ["post_release_elbow_extension", action.post_release_elbow_extension],
      ["post_release_lateral_drift", action.post_release_lateral_drift],
      ["pre_release_ball_path", action.pre_release_ball_path],
      ["landing_observation", action.landing_observation],
    ];
    for (const [id, value] of observations) {
      if (value) addFact(id, value.status || "OBSERVED", value, [
        value.start_frame, value.end_frame, value.frame_index, value.high_set_start_frame,
        value.high_set_end_frame, value.continued_loading_end_frame, value.body_rise_frame,
        value.ball_catch_up_frame, value.max_extension_frame, value.furthest_frame,
      ]);
    }
    const candidateRefs = {
      coordination_ball_reversal: ["ball_loading_sequence", "release_event"],
      coordination_early_hand_set: ["early_hand_set_sequence", "release_event"],
      coordination_pause: ["pre_release_motion_pause", "release_event"],
      coordination_late_ball: ["late_ball_lift_sequence", "release_event"],
    };
    const factIds = new Set(facts.map((fact) => fact.id));
    const eligibleFindings = (plan.reviews || []).filter((item) => candidateRefs[item.code]).map((item) => ({
      code: item.code,
      rule_id: item.rule?.id || item.ruleId || null,
      title: item.title,
      observation: item.detail,
      possible_effect: item.impact || plan.impact,
      cue: item.cue || plan.drill,
      evidence_refs: candidateRefs[item.code].filter((id) => factIds.has(id)),
    })).filter((item) => item.evidence_refs.length);
    return {
      schema_version: "p-shot-coach-evidence-1",
      shot_id: report?.analysis_provenance?.source_fingerprint || null,
      source_versions: report?.analysis_provenance || {},
      analysis_status: plan.status,
      user_context: normalizeUserContext(userContext),
      facts,
      eligible_findings: eligibleFindings,
      deterministic_result: {
        code: plan.primary?.code || null,
        title: plan.headline,
        observation: plan.primary?.detail || null,
        interpretation: plan.impact || null,
        cue: plan.drill || null,
      },
      policy: {
        scope: "single_shot_observation",
        frame_numbering: "one_based_user_visible",
        may_select_only_eligible_findings: true,
        may_return_no_supported_issue: true,
        user_context_may_prioritize_but_cannot_prove_a_finding: true,
        prohibited_claims: ["命中因果", "肌肉力量", "伤病风险", "唯一正确姿势", "长期动作习惯"],
      },
      media_evidence: [],
    };
  }

  function applyCoachDecision(plan, response) {
    const decision = response?.decision;
    if (!plan || response?.status !== "APPLIED" || !decision) return plan;
    const candidates = new Map((plan.reviews || []).filter((item) => item.code).map((item) => [item.code, item]));
    if (decision.status === "USE_CANDIDATE" && !candidates.has(decision.selected_code)) return plan;
    if (!["USE_CANDIDATE", "NO_SUPPORTED_ISSUE", "WITHHELD"].includes(decision.status)) return plan;
    const coachAgent = {
      applied: true,
      provider: response.provider,
      model: response.model,
      status: decision.status,
      evidenceRefs: decision.evidence_refs || [],
    };
    if (decision.status === "USE_CANDIDATE") {
      const candidate = candidates.get(decision.selected_code);
      const primary = { ...candidate, title: decision.title, detail: decision.observation, evidenceDetail: candidate.detail };
      return {
        ...plan,
        headline: decision.title,
        primary,
        reviews: [primary, ...(plan.reviews || []).filter((item) => item.code !== candidate.code)],
        drill: decision.cue,
        impact: decision.interpretation,
        coachAgent,
      };
    }
    const base = plan.primary || {};
    const primary = {
      ...base,
      code: decision.status === "WITHHELD" ? "coach_withheld" : "coach_no_supported_issue",
      focusCode: "maintain",
      ruleId: null,
      rule: null,
      title: decision.title,
      detail: decision.observation || decision.withheld_reason,
    };
    return {
      ...plan,
      available: decision.status !== "WITHHELD",
      status: decision.status === "WITHHELD" ? "PARTIAL_EVIDENCE" : "NO_SUPPORTED_ISSUE",
      headline: decision.title,
      primary,
      reviews: [primary],
      drill: decision.cue,
      impact: decision.interpretation,
      ideal: null,
      coachAgent,
    };
  }

  function coachPresentation(plan) {
    const primary = plan?.primary;
    const code = primary?.focusCode || primary?.code;
    const presentations = {
      early_ball_set: {
        headline: ["仍继续下沉", "没有连成", "分成了两段"],
        evidence: ["反向重启", "继续下沉"],
        cue: ["连续向上", "连着完成"],
      },
      pre_release_pause: {
        headline: ["共同停顿", "停了一下"],
        evidence: ["重新启动", "接近静止"],
        cue: ["一口气完成"],
      },
      late_ball_lift: {
        headline: ["随后才追上", "随后才跟上"],
        evidence: ["没有同步抬高", "启动不同步"],
        cue: ["同步向上"],
      },
      maintain: {
        headline: ["连续接上", "没有证据充分的主要问题", "证据不足", "暂不比较"],
        evidence: ["没有发现证据充分的中断", "不能据此"],
        cue: ["保持", "先不要"],
      },
      moving_shot_context: {
        headline: ["明显横移", "移动投篮"],
        evidence: ["收球脚步"],
        cue: ["回看这段横移"],
      },
      rear_view_context: {
        headline: ["主要从背面", "不是标准侧面"],
        evidence: ["偏背面"],
        cue: ["侧面或斜前方"],
      },
      front_view_context: {
        headline: ["主要从正面", "不是标准侧面"],
        evidence: ["偏正面"],
        cue: ["标准侧面"],
      },
      timing_context: {
        headline: ["时间轴包含定格", "重复画面"],
        evidence: ["逐帧回看", "不换算毫秒"],
        cue: ["原始正常速度视频"],
      },
    };
    const contextOnly = ["moving_shot_context", "rear_view_context", "front_view_context", "timing_context", "camera_movement_context", "pose_only_body_sequence"].includes(primary?.code);
    const unavailable = !plan?.available || plan?.status === "PARTIAL_EVIDENCE";
    const emphasis = presentations[code] || presentations[primary?.code] || { headline: [], evidence: [], cue: [] };
    const scope = primary?.code === "pose_only_body_sequence"
      ? "球何时离手、出手角度、腿手时差和球速"
      : ["rear_view_context", "front_view_context"].includes(primary?.code)
      ? "左右肘膝角、身体倾斜和正侧面投影"
      : primary?.code === "moving_shot_context"
        ? "移动中的脚步是否需要调整"
        : unavailable
          ? "动作好坏、原因和具体改法"
          : "手指触球、拨腕方向、篮球旋转和三维关节角度";
    return {
      ...emphasis,
      tone: contextOnly || unavailable || plan?.status === "SINGLE_OBSERVATION" ? "neutral" : plan?.status === "NO_SUPPORTED_ISSUE" ? "positive" : "finding",
      scope,
    };
  }

  function conditionalInference(plan) {
    if (plan?.status !== "PILOT_FINDING" || !plan.impact) return null;
    return {
      text: plan.impact,
      note: "这条解释结合了画面和教练经验，具体原因还需要试投验证。",
    };
  }

  // Display copy only: rule selection and its measured evidence stay unchanged.
  function playerReport(plan) {
    const primary = plan?.primary || plan?.reviews?.[0] || {};
    const readableDetail = item => item.code === "loading_torso_lean"
      ? (item.evidenceDetail || item.detail || "").replace("上身与竖直方向的夹角增加约", "下蹲时，上身比准备时多倾斜了约")
        .replace("二维画面不能单独判断这是向前还是向后，因此这次只作为提醒。", "").trim()
      : item.code === "high_hand_preparation"
        ? (item.evidenceDetail || item.detail || "").replace("这里看的是手和腿的顺序，不把它当作已经确认的篮球离手。", "").replace("球什么时候离手，这段画面还没看清。", "").trim()
        : item.code === "pose_only_observation"
          ? (item.evidenceDetail || item.detail || "").replace("这是二维姿态观察；球离手时刻未确认，因此不据此判断前倾是否影响出手、发力或命中。", "").replace("球离手的过程还没看清，这个角度也解释不了发力和命中。", "").trim()
          : item.evidenceDetail || item.detail;
    const tips = {
      high_hand_preparation: "球离手的过程还没看清，这里只能比较手和腿的顺序。两段式出手是否顺畅，要连着看后续动作。",
      pose_only_observation: "角度取自画面里肩到髋的连线。这个机位看不清身体倾斜的前后方向。",
      loading_torso_lean: "角度记录的是下蹲前后的倾斜变化。前倾还是后仰，这个机位还分不清；这项也没有统一的标准角度。",
      torso_change: "这里记录的是画面中的倾斜变化。是否需要调整，要结合投篮方式、距离和多次投篮的表现。",
      early_arm_drop: "这项只记录离手后的手臂位置。它对命中的影响，还需要多次试投来比较。",
      incomplete_arm_extension: "这里记录的是伸臂幅度，手臂力量和命中影响还无法从这段画面确定。肘角没有统一标准；伸臂时保持自然，避免刻意锁肘。",
      coach_no_supported_issue: "同距离再投几球，留意举球和起身能否连续接上。",
    };
    const copy = {
      high_hand_preparation: ["手举高后，膝盖还弯着等了一会儿", readableDetail(primary), "如果自己也觉得这段卡，近距离试着让举手和起身连起来。", "如果平时就在这里停一下，比较保留和缩短这段等待时的手感。"],
      pose_only_body_sequence: [primary.title || "屈膝和举手的顺序可以回看", readableDetail(primary), plan?.drill || "保持原动作，再拍几球比较节奏。", "这里看清了身体动作的顺序。要比较球和身体的配合，还需确认篮球何时离手。"],
      pose_only_observation: [primary.title || "上身姿态可以回看", readableDetail(primary), "保持原动作，再拍几次同一距离的投篮。", "这次先保留原动作，调整上身姿态的依据还不充分。"],
      loading_torso_lean: ["下蹲时，上身比准备时更倾斜", readableDetail(primary), "保持原动作，再拍几次同一距离的投篮。", "这个机位能看出倾斜幅度的变化，前后方向还看不清。"],
      torso_change: ["起身到出手，上身倾斜发生变化", readableDetail(primary), "保持原动作，连着回看起身到出手的过程。", "这个机位能看出倾斜幅度的变化，前后方向还看不清。"],
      coordination_early_hand_set: ["手举高后，身体还在下蹲", "这一球先把双手举到肩膀上方，接着继续下蹲，最后才起身出手。", "先开始下蹲，再让举球和起身连着完成。", "出手前可能多了一次调整。回看双手到达高位后，身体还下蹲了多久。"],
      coordination_ball_reversal: ["球举起来后，又落下去一次", "出手前，球先上举，又随身体下沉回落，随后才重新向上。", "试着让举球和起身连起来，减少中间这次回落。", "这次回落可能让出手节奏多一次调整，可以和连贯完成的一球比较。"],
      coordination_pause: ["起身到出手，中间停了一下", "身体已经开始向上，但身体和投篮臂一起停住，之后才继续出手。", "从起身到出手连着完成，中间不要刻意等待。", "这个停顿可能让出手需要重新启动，可以试一球不停顿的动作作比较。"],
      coordination_late_ball: ["身体起来了，球才跟上", "身体先向上，球还留在较低的位置，后面才集中抬起来。", "起身时就让球跟着向上，别留到最后突然抬球。", "球晚一步跟上，可能让最后的出手更仓促。可以试着把两者连起来。"],
      ball_behind_head: ["球举到头后，又回到前面出手", "球在出手前绕到头部后方，随后又向前返回。", "近距离试一球，减少举球时绕到头后的动作。", "这可能增加出手前调整球位置的需要；是否影响命中，要继续比较。"],
      early_arm_drop: ["球离手后，投篮手多在肩膀以下", "从离手那一帧往后看，留意投篮手何时降到肩膀以下。", "自然完成出手，再和原动作比较几球。", "先回看球离手前后，看看伸臂是否自然接到收手，再决定是否调整。"],
      incomplete_arm_extension: ["离手后，投篮臂仍保持弯曲", "投篮肘在离手后继续伸展的幅度较小。", "试着自然送完出手。", "可以比较自然送完出手时的手感和进球表现，再决定是否保留这个改动。"],
      coordination_continuous: ["这球的动作衔接比较连贯", "看清的起身和举球能连起来，中间没有明显停顿。", "保持现在的出手节奏。", "接下来看看同一距离的几次投篮，能否保持这样的连贯表现。"],
    }[primary.code];
    const useCopy = copy && (!plan.coachAgent?.applied || plan.coachAgent.status === "USE_CANDIDATE");
    const title = (useCopy ? copy[0] : plan?.headline || "这次还不能判断动作")
      .replace(/^本次没有证据充分的主要问题$/, "这球暂时没有需要优先调整的地方");
    const observation = useCopy ? copy[1] : primary.detail || "关键动作还没看清。";
    const noIssue = primary.code === "coach_no_supported_issue";
    const cue = (noIssue ? "保持现在的出手节奏。" : useCopy ? copy[2] : plan?.drill || "保持原动作，把下一球完整拍下来。")
      .replace(/^下一球先保持这次出手的节奏，不用刻意改动作。$|^下一球保持现在这个出手节奏，不用刻意改动作。$/, "保持现在的出手节奏。");
    const explanation = (noIssue ? "先保留这次的节奏，再看看接下来几球是否同样顺手。" : useCopy
      ? copy[3] : plan?.impact || "先看清对应动作，再讨论怎么调整。")
      .replace("这些数字只说明本次可测的先后顺序没有明显断开，不代表已经确认练习类型或腿部发力方式，也不能说明命中原因或长期习惯。", "这球的动作衔接连贯。")
      .replace("这些数字只说明本次可测的身体和举球顺序没有明显断开，不能说明长期习惯或为什么进或不进。", "这球的动作衔接连贯。");
    const withheldCopy = {
      "举球和下蹲是否连贯": ["篮球上举后，有没有再次回落", "要判断上举后是否再次回落，还需要连着看清准备到出手的篮球位置。"],
      "举手和下蹲的先后": ["手举高后，身体有没有继续下蹲", "手举到高位和身体继续下蹲这段过程还没能连起来对照。"],
      "起身到出手是否停顿": ["起身到出手，中间有没有停住", "起身到出手的动作还没能连起来判断，暂时看不准中间有没有停住。"],
      "举球有没有跟上起身": ["起身后，篮球是否晚一步跟上", "身体起身和篮球上举还没能连起来对照，暂时不判断谁先谁后。"],
    };
    const supporting = [...(plan?.reviews || []).filter(item => item.code !== primary.code), ...(plan?.supportingResults || [])]
      .filter((item, index, items) => items.findIndex(other => (other.code || other.title) === (item.code || item.title)) === index)
      .map(item => item.state === "withheld" && withheldCopy[item.title] ? { ...item, title: withheldCopy[item.title][0], detail: withheldCopy[item.title][1] }
        : item.code === "loading_torso_lean" ? { ...item, title: "下蹲时，上身比准备时更倾斜", detail: readableDetail(item), tip: "这项暂时保留原动作。" + tips.loading_torso_lean }
        : item.code === "coordination_checks" ? { ...item, title: "举球、起身和出手的衔接", detail: item.detail.replaceAll("。 ", "。\n") } : item);
    const relatedOrder = primary.code === "coordination_early_hand_set"
      ? plan.reviews?.find(item => item.code === "coordination_ball_reversal")?.detail : null;
    const evidenceParts = [readableDetail(primary) || observation, relatedOrder].filter(Boolean);
    const normal = ["coordination_continuous", "coach_no_supported_issue"].includes(primary.code);
    const referenceRule = catalog.ruleById(primary.rule?.id || primary.ruleId) || primary.rule;
    const diagnosisReferences = referenceRule?.sources || (primary.code === "high_hand_preparation" ? catalog.preparationSources
      : primary.code === "pose_only_observation" ? [catalog.sources.freePosture] : normal ? catalog.normalSources : []);
    const evidenceNote = referenceRule?.evidenceNote || (primary.code === "high_hand_preparation" ? catalog.preparationNote
      : primary.code === "pose_only_observation" ? "这些研究观察的是罚球离手时的姿态。本次记录的是下蹲姿态，调整依据还不充分。" : normal ? catalog.normalNote : null);
    const canCompare = plan?.available !== false && ["PILOT_FINDING", "SINGLE_OBSERVATION", "NO_SUPPORTED_ISSUE", "POSE_ONLY"].includes(plan?.status);
    const practice = canCompare ? plan.status === "POSE_ONLY"
      ? primary.code === "high_hand_preparation" ? catalog.preparationPractice
        : primary.code === "pose_only_body_sequence"
          ? "保持原动作，在同一机位和距离连拍几球，逐帧比较屈膝与双手抬到肩膀上方的先后及节奏，再记录每球的手感和是否投进。这里还没确认篮球离手，只比较身体动作。"
          : catalog.posePractice
      : referenceRule?.practice || (normal ? catalog.normalPractice : null) : null;
    const practiceReferences = !practice ? [] : plan.status === "POSE_ONLY" || normal ? catalog.reviewSources : referenceRule?.practiceSources || [];
    const references = [...diagnosisReferences, ...practiceReferences].filter((source, index, all) => all.findIndex(other => other.id === source.id) === index);
    return { title, observation, cue, explanation, tip: tips[primary.code] || null, evidence: evidenceParts.join(" "), evidenceParts, supporting, references, evidenceNote, practice };
  }

  function playerSummary(plan, action, identityConfirmed, fileName, context) {
    const copy = playerReport(plan);
    const primary = plan.primary || plan.reviews?.[0];
    const range = Number.isFinite(primary?.startFrame) && Number.isFinite(primary?.endFrame)
      ? `对应第 ${displayFrame(primary.startFrame)}～${displayFrame(primary.endFrame)} 帧` : "";
    const release = releaseFrameRange(action, identityConfirmed);
    const label = plan.available && plan.status !== "CONTEXT_ONLY" ? "下一球" : "下一步";
    return [
      `P-SHOT · ${fileName}`, userContextSummary(context),
      copy.title, copy.observation !== copy.title ? copy.observation : "",
      range, release === "未确认" ? "离手时刻未确认" : `离手：${release}`,
      `${label}：${copy.cue}`,
    ].filter(Boolean).join("\n");
  }

  function angleReportFrames(frames, item) {
    const clip = frames.filter(frame => frame.frame_index >= item.startFrame && frame.frame_index <= item.endFrame);
    if (!clip.length) return [];
    const focus = clip.find(frame => frame.frame_index === item.frameIndex);
    const selected = [clip[0], focus || clip[Math.floor(clip.length / 2)], clip.at(-1)];
    return [...new Set(selected)];
  }

  function supportingSummary(plan) {
    const items = playerReport(plan).supporting;
    return [["finding", "其他值得留意的动作"], ["observed", "这一球的其他表现"], ["withheld", "这次还没看清的地方"]].map(([state, title]) => {
      const selected = items.filter(item => (item.state || "finding") === state);
      if (!selected.length) return "";
      return [title, ...selected.map(item => {
        const copy = playerReport({ status: "PILOT_FINDING", headline: item.title, primary: item });
        return [copy.title, state === "finding" ? copy.observation : item.detail,
          state === "finding" && copy.observation !== item.detail ? item.detail : null,
          item.tip || copy.tip ? `小提示：${item.tip || copy.tip}` : null].filter(Boolean).join("\n");
      })].join("\n\n");
    }).filter(Boolean).join("\n\n");
  }

  function referenceSummary(plan) {
    const copy = playerReport(plan);
    if (!copy.references.length) return "";
    return [copy.practice ? `下一组怎么比较\n${copy.practice}` : null, ["loading_torso_lean", "torso_change"].includes(plan?.primary?.code) ? "这些资料能解释什么" : "这条判断和建议的依据", copy.evidenceNote, ...copy.references.map(source =>
      `${source.citation}（${source.kind}；${source.role}）\n具体发现：${source.finding}\n与这一球的关系：${source.relevance}\n研究范围：${source.scope}\n原文位置：${source.locator}\n${source.url}`,
    )].filter(Boolean).join("\n\n");
  }

  function releaseFrameRange(action, identityConfirmed = true) {
    const interval = action?.release_epoch_frames;
    if (!identityConfirmed || action?.release_event_status === "UNVERIFIED_FALLBACK" || action?.status !== "AVAILABLE") return "未确认";
    if (Array.isArray(interval) && interval.length === 2 && interval.every(Number.isFinite)) {
      return `第 ${displayFrame(interval[0])}～${displayFrame(interval[1])} 帧`;
    }
    return Number.isFinite(action?.release_frame) ? `约第 ${displayFrame(action.release_frame)} 帧` : "未确认";
  }

  function poseFrameNote(frame) {
    if (!frame?.pose) return "这一帧没看清身体动作，可以对照原画面。";
    return frame.pose.pose_observation_type === "ESTIMATED_SHORT_GAP"
      ? "身体虚线是根据前后画面补出的，关节位置可能有偏差。"
      : "身体实线标出了识别到的关节位置，可以对照原画面查看。";
  }

  function prefetchEvidenceFrames(frames, startIndex) {
    let cursor = startIndex;
    return index => {
      cursor = Math.max(cursor, index);
      while (cursor < Math.min(index + 4, frames.length - 1)) {
        const source = frames[++cursor]?.image_data_url;
        if (source) { const image = new Image(); image.src = source; }
      }
    };
  }

  function actionPhaseLabel(phase) {
    return { loading: "下蹲", upward_drive: "起身" }[phase?.key] || phase?.label || "动作回看";
  }

  function shotStoryboard(action, plan, frames = []) {
    if (action?.status !== "AVAILABLE" || action.pose_identity_continuity?.status === "UNSTABLE") return [];
    const available = frames.filter(frame => frame.image_data_url && Number.isFinite(frame.frame_index));
    if (!available.length) return [];
    const primary = plan?.available ? plan.primary : null;
    const copy = playerReport(plan);
    if (plan?.status === "POSE_ONLY" && primary?.code === "pose_only_body_sequence") {
      const clipFrames = available.filter(frame => frame.frame_index >= Math.max(0, primary.startFrame - 4)
        && frame.frame_index <= primary.endFrame + 8);
      return clipFrames.length < 2 ? [] : [{ title: "屈膝与举手", note: "回看身体下沉到双手举起的过程；这里不标注篮球离手。",
        startFrame: clipFrames[0].frame_index, endFrame: clipFrames.at(-1).frame_index,
        frames: clipFrames, focus: true, observation: copy.observation,
        explanation: copy.explanation, cue: copy.cue, evidence: copy.evidence }];
    }
    const releaseConfirmed = plan?.status !== "POSE_ONLY" && action.release_event_status !== "UNVERIFIED_FALLBACK";
    const phaseGroups = [
      { keys: ["loading"], title: "下蹲与持球", note: "看身体下沉时，球和投篮手怎样移动。" },
      { keys: ["upward_drive"], title: "起身与举球", note: "看身体起身与举球的先后。" },
      { keys: ["release", "follow_through"], title: releaseConfirmed ? "离手与随挥" : "手臂伸展与随挥",
        note: releaseConfirmed ? "看球离手前后，投篮臂怎样继续运动。" : "看手臂伸展后的动作；这一段不能确认球离手时刻。" },
    ];
    const phases = action.phases || [];
    const storyboard = phaseGroups.flatMap(group => {
      const matching = phases.filter(phase => group.keys.includes(phase.key)
        && Number.isFinite(phase.start_frame) && Number.isFinite(phase.end_frame));
      if (!matching.length) return [];
      const start = Math.min(...matching.map(phase => phase.start_frame));
      const end = Math.max(...matching.map(phase => phase.end_frame));
      const clipFrames = available.filter(frame => frame.frame_index >= start && frame.frame_index <= end);
      if (clipFrames.length < 2) return [];
      return [{ title: group.title, note: group.note, startFrame: clipFrames[0].frame_index,
        endFrame: clipFrames.at(-1).frame_index, frames: clipFrames }];
    });
    if (!primary || !storyboard.length) return storyboard;
    const focus = Number.isFinite(primary.frameIndex) ? primary.frameIndex
      : Number.isFinite(primary.startFrame) && Number.isFinite(primary.endFrame)
        ? Math.round((primary.startFrame + primary.endFrame) / 2) : null;
    const selected = focus == null ? -1 : storyboard.reduce((best, stage, index) =>
      Math.abs(Math.max(stage.startFrame, Math.min(focus, stage.endFrame)) - focus)
      < Math.abs(Math.max(storyboard[best].startFrame, Math.min(focus, storyboard[best].endFrame)) - focus)
        ? index : best, 0);
    if (selected >= 0) storyboard[selected] = { ...storyboard[selected], focus: true,
      observation: copy.observation, explanation: copy.explanation, cue: copy.cue,
      evidence: copy.evidence };
    return storyboard;
  }

  function shotSessionSummary(entries = []) {
    const records = entries.filter((entry, index) => !entry.fingerprint
      || entries.findLastIndex(item => item.fingerprint === entry.fingerprint) === index);
    if (records.length < 2) return null;
    const latest = records.at(-1);
    const comparable = latest.setup ? records.filter(entry => entry.setup === latest.setup && entry.code) : [];
    const counts = new Map();
    comparable.forEach(entry => counts.set(entry.code, (counts.get(entry.code) || 0) + 1));
    const repeated = [...counts].filter(([, count]) => count >= 2)
      .sort((a, b) => b[1] - a[1]).map(([code, count]) => ({
        title: comparable.find(entry => entry.code === code).title, count,
      }));
    return { records, comparableCount: comparable.length, repeated };
  }

  function shotAnalysisAngles(report, action = report?.action_sequence, identityConfirmed = true) {
    if (action?.status !== "AVAILABLE" || action.pose_identity_continuity?.status === "UNSTABLE") return [];
    const scope = coordinationV2Plan(action, identityConfirmed);
    if (!scope.available || ["WITHHELD", "CONTEXT_ONLY", "POSE_ONLY"].includes(scope.status)) return [];
    const rows = action.series || [];
    const at = frame => rows.find(row => row.frame_index === frame && !row.pose_identity_break && !row.pose_identity_ambiguous);
    const deepest = action.deepest_knee_bend;
    const deepestRow = at(deepest?.frame_index);
    const releaseConfirmed = identityConfirmed && action.release_event_status !== "UNVERIFIED_FALLBACK";
    const timed = releaseConfirmed && action.timing_quality?.supports_physical_timing === true;
    const event = key => action.coordination_v2?.timeline?.find(item => item.key === key);
    const timeRange = item => {
      const range = item?.relative_to_release_ms_range;
      if (Array.isArray(range) && range.length === 2 && range.every(Number.isFinite) && range[0] <= range[1]) return range;
      return Number.isFinite(item?.relative_to_release_ms) ? [item.relative_to_release_ms, item.relative_to_release_ms] : null;
    };
    const timeLabel = item => {
      if (item.key === "release") return releaseFrameRange(action, identityConfirmed);
      const range = timeRange(item);
      if (!timed || !range) return `第 ${displayFrame(item.frame_index)} 帧`;
      const span = (a, b) => a === b ? `${a}` : `${a}～${b}`;
      if (range[1] < 0) return `离手前约 ${span(Math.abs(range[1]), Math.abs(range[0]))} 毫秒`;
      if (range[0] > 0) return `离手后约 ${span(range[0], range[1])} 毫秒`;
      return "离手附近";
    };
    const items = [];
    const loadingStart = action.phases?.find(phase => phase.key === "loading")?.start_frame ?? deepest?.frame_index;
    const add = (title, observation, note, frameIndex, startFrame = loadingStart, endFrame = action.release_frame) => {
      items.push({ title, observation, note, frameIndex, startFrame, endFrame, code: "maintain" });
    };
    const moments = [
      ["loading_onset", "开始下蹲"], ["deepest_loading", "膝盖最弯"],
      ...(identityConfirmed ? [["ball_rise_start", "球开始上行"]] : []),
      ...(releaseConfirmed ? [["release", "球离手"], ["pelvis_apex", "骨盆画面最高点"]] : []),
    ].map(([key, label]) => ({ ...event(key), label })).filter(item => Number.isFinite(item.frame_index))
      .sort((a, b) => a.frame_index - b.frame_index).map(item => `${item.label}：${timeLabel(item)}`);
    if (moments.length >= 2) add("动作先后", moments.join("；"), timed ? "各时刻以离手为参照。离手落在几帧之间时，用时间范围标记。" : "按原视频帧号回看各个动作；本次不换算实际用时。", event("deepest_loading")?.frame_index, loadingStart, Math.max(action.release_frame, event("pelvis_apex")?.frame_index ?? action.release_frame));

    const ballLoading = action.ball_loading_sequence;
    const earlyHands = action.early_hand_set_sequence;
    const lateBall = action.late_ball_lift_sequence;
    if (identityConfirmed && ballLoading?.status === "FLAGGED" && ballLoading.classification === "early_ball_set_then_dip"
      && ballLoading.early_lift?.start_frame < ballLoading.early_lift?.end_frame
      && ballLoading.early_lift.end_frame < ballLoading.continued_loading?.start_frame
      && Number.isFinite(ballLoading.continued_loading.end_frame)) {
      add("球和腿的配合", `第 ${displayFrame(ballLoading.early_lift.start_frame)}～${displayFrame(ballLoading.early_lift.end_frame)} 帧球先上行，随后在继续下蹲时回落，到第 ${displayFrame(ballLoading.continued_loading.end_frame)} 帧附近才重新向上。`, "从身体继续下蹲处慢放，留意球的位置。", ballLoading.continued_loading.end_frame, ballLoading.early_lift.start_frame);
    } else if (earlyHands?.status === "FLAGGED" && [earlyHands.high_set_start_frame, earlyHands.high_set_end_frame, earlyHands.knee_bend_deg].every(Number.isFinite)) {
      add("手和腿的配合", `第 ${displayFrame(earlyHands.high_set_start_frame)}～${displayFrame(earlyHands.high_set_end_frame)} 帧手已举高，膝盖随后仍继续弯曲约 ${Math.round(earlyHands.knee_bend_deg)}°。`, "这里依据手与膝盖的位置；没有确认篮球时不推断球路。", earlyHands.high_set_end_frame, earlyHands.high_set_start_frame);
    } else if (identityConfirmed && lateBall?.status === "FLAGGED" && [lateBall.body_rise_frame, lateBall.ball_catch_up_frame].every(Number.isFinite)) {
      add("球和腿的配合", `身体到第 ${displayFrame(lateBall.body_rise_frame)} 帧已经起身，球到第 ${displayFrame(lateBall.ball_catch_up_frame)} 帧才明显跟上。`, "只描述画面中的先后，不把它当作投短的原因。", lateBall.body_rise_frame, lateBall.start_frame ?? deepest?.frame_index, lateBall.ball_catch_up_frame);
    } else if (identityConfirmed && [ballLoading, earlyHands, lateBall].every(fact => fact?.status === "OBSERVED")) {
      add("球和腿的配合", "拍清的这段没有看到明显的举球回落、先举手后继续下蹲，或身体先起而球晚跟上的情况。", "这只说明本次可见动作，没有给出统一的理想节奏。", deepest?.frame_index);
    }

    const sideView = action.pose_view_context?.status === "SIDE_OR_FRONT";
    if (sideView && Number.isFinite(deepest?.angle_deg) && deepestRow) {
      add("下蹲与回升", `第 ${displayFrame(deepest.frame_index)} 帧膝盖最弯，画面中的膝角约 ${Math.round(deepest.angle_deg)}°${timed && event("deepest_loading") ? `，${timeLabel(event("deepest_loading"))}` : ""}。`, "膝角取自这个机位的最低点画面。", deepest.frame_index);
    }
    const ballAtLow = identityConfirmed && report?.dense_ball_observations?.frames?.find(frame => frame.frame_index === deepest?.frame_index);
    const ballY = ballAtLow?.selected_ball_observation?.center_y_px;
    const points = ballAtLow?.pose?.keypoints || [];
    const landmarks = [points[0], points[5], points[6]];
    if (sideView && deepestRow && Number.isFinite(ballY) && landmarks.every(point => Number.isFinite(point?.y) && point.confidence >= 0.25)
      && ballAtLow.pose?.pose_observation_type === "OBSERVED_MODEL_POSE") {
      const shoulderY = (points[5].y + points[6].y) / 2;
      const place = ballY < points[0].y ? "鼻尖上方" : ballY < shoulderY ? "脸与肩之间" : "肩膀以下";
      add("最低点的球位", `膝盖最弯的第 ${displayFrame(deepest.frame_index)} 帧，球在画面中位于${place}。`, "在同一帧里对照球和头部的位置。", deepest.frame_index, Math.max(0, deepest.frame_index - 4), deepest.frame_index + 4);
    }

    const armReady = sideView && action.shooting_side_reliability?.status === "SUPPORTED";
    const kneePeak = event("knee_extension_peak"), elbowPeak = event("elbow_extension_peak");
    const peakGap = action.coordination_v2?.metrics?.knee_to_elbow_peak_ms ?? action.knee_to_elbow_peak_ms;
    const inExtension = peak => Number.isFinite(peak?.frame_index) && peak.frame_index >= deepest?.frame_index && peak.frame_index <= action.release_frame;
    if (armReady && timed && hasMeasuredKneeExtension(action) && inExtension(kneePeak) && inExtension(elbowPeak) && Number.isFinite(peakGap)) {
      const order = peakGap > 0 ? `膝部伸展变化最快后约 ${peakGap} 毫秒，投篮侧肘部才达到最快变化` : peakGap < 0
        ? `投篮侧肘部伸展变化最快后约 ${Math.abs(peakGap)} 毫秒，膝部才达到最快变化` : "膝部与投篮侧肘部在同一帧附近达到最快伸展变化";
      add("腿和投篮臂的衔接", `${order}。`, "这里比较这个机位下伸膝与伸肘的先后。", elbowPeak.frame_index, deepest.frame_index);
    }
    if (armReady && Number.isFinite(action.release_elbow_angle_deg) && releaseConfirmed) {
      add("出手时的手臂", `球离手附近，投篮侧肘角约 ${Math.round(action.release_elbow_angle_deg)}°。`, "只报画面中能认准的投篮臂；当前没有可靠肩角，不设固定目标角度。", action.release_frame, Math.max(0, action.release_frame - 6), action.release_frame + 6);
    }
    const apex = event("pelvis_apex");
    if (timed && Number.isFinite(apex?.frame_index) && timeRange(apex)) {
      add("出手与身体上升", `骨盆到达画面最高点的时刻：${timeLabel(apex)}。`, "对照球离手和骨盆在画面中升到最高的两个时刻。", apex.frame_index, Math.min(deepest?.frame_index ?? action.release_frame, apex.frame_index), Math.max(action.release_frame, apex.frame_index) + 4);
    }
    if (sideView && Number.isFinite(action.loading_to_release_torso_lean_change_deg)) {
      add("上身姿态变化", `从膝盖最弯到出手，上身在画面中的倾斜变化约 ${Math.round(Math.abs(action.loading_to_release_torso_lean_change_deg))}°。`, "这个机位只能量二维变化，不凭它判断前倾、后仰或命中原因。", action.release_frame, deepest?.frame_index);
    }
    return items;
  }

  function actionKeyframes(report) {
    const action = report?.action_sequence;
    const identityConfirmed = !report?.p_eye || ballIdentityStatus(report.p_eye, action) === "CONFIRMED";
    if (action?.status !== "AVAILABLE" || action.pose_identity_continuity?.status === "UNSTABLE") return (report?.frames || []).filter(frame => frame.key !== "release")
      .map((frame, index) => ({ ...frame, label: `动作参考画面 ${index + 1}` }));
    if (releaseFrameRange(action, identityConfirmed) === "未确认") {
      const track = (report.p_eye?.pose_track || []).filter(item => Number.isFinite(item.frame_index)
        && item.pose?.person_count === 1 && !item.pose?.identity_break && !item.pose?.identity_ambiguous);
      const first = track[0]?.frame_index ?? report.dense_ball_observations?.frames?.[0]?.frame_index;
      const posePlan = coordinationV2Plan({ ...action, pose_track: report.p_eye?.pose_track }, false);
      const primary = posePlan.primary?.code === "pose_only_body_sequence" ? posePlan.primary : null;
      const candidates = [["片段开头", first]];
      if (primary && primary.dipFrame > first + 3) candidates.push(["膝盖最弯", primary.dipFrame]);
      if (primary) {
        candidates.push(["双手举过肩", primary.liftFrame]);
        const later = track.find(item => item.frame_index >= primary.liftFrame + 10
          && item.frame_index <= primary.liftFrame + 15);
        if (later) candidates.push(["举手后的动作", later.frame_index]);
        const lowered = track.find((item, index) => item.frame_index >= primary.liftFrame + 12
          && item.pose?.keypoints?.[9]?.[1] >= item.pose?.keypoints?.[5]?.[1]
          && item.pose?.keypoints?.[10]?.[1] >= item.pose?.keypoints?.[6]?.[1]
          && track[index + 1]?.frame_index === item.frame_index + 1
          && track[index + 1]?.pose?.keypoints?.[9]?.[1] >= track[index + 1]?.pose?.keypoints?.[5]?.[1]);
        if (lowered) candidates.push(["双手回落", lowered.frame_index]);
      }
      if (!primary) return (report.frames || []).filter(frame => frame.key !== "release")
        .map((frame, index) => ({ ...frame, label: `动作参考画面 ${index + 1}` }));
      return candidates.filter(([, index], position) => Number.isFinite(index)
        && candidates.findIndex(([, other]) => other === index) === position).flatMap(([label, index]) => {
        const source = report.dense_ball_observations?.frames?.find(frame => frame.frame_index === index && frame.image_data_url);
        return source ? [{ key: "body_observation", label, frame_index: index, time: source.timestamp,
          dataUrl: source.image_data_url, pose: source.pose }] : [];
      }).sort((a, b) => a.frame_index - b.frame_index);
    }
    const setup = (report.frames || []).find(frame => frame.key === "setup");
    const moments = [
      ["setup", "准备", setup?.frame_index],
      ["dip", "下沉最低点", action.deepest_knee_bend?.frame_index],
      ["release", releaseFrameRange(action, identityConfirmed) === "未确认" ? null : "离手附近", action.release_frame],
      ["follow_through", "随挥", action.phases?.find(phase => phase.key === "follow_through")?.start_frame],
      ["landing", "落地", action.landing_observation?.status === "AVAILABLE" ? action.landing_observation.landing_frame : null],
    ];
    return moments.flatMap(([key, label, index]) => {
      if (!label || !Number.isFinite(index)) return [];
      const source = report.dense_ball_observations?.frames?.find(frame => frame.frame_index === index && frame.image_data_url);
      const original = report.frames?.find(frame => frame.frame_index === index);
      if (!source && !original) return [];
      return [{ ...original, key, label, frame_index: index, time: source?.timestamp ?? original.time, dataUrl: source?.image_data_url || original.dataUrl, pose: source?.pose || original?.pose }];
    }).sort((a, b) => a.frame_index - b.frame_index);
  }

  function trackStatus(track, measurement) {
    const detected = Number(track?.detection_frame_count || 0);
    if (!track) return { state: "warn", label: "未启用", text: "这次还没有完整球路。" };
    if (measurement?.trusted_flight) return { state: "ok", label: "路线完整", text: "出手后的篮球位置足够连续，可以画出路线。" };
    if (!detected) return { state: "warn", label: "没有完整路线", text: "出手后没有找到足够多的篮球位置。" };
    return { state: "warn", label: "路线不完整", text: "看到了部分篮球位置，但中间缺失较多，暂时不能测速度或角度。" };
  }

  function fitFlightCurve(frames, quality, releaseFrame = null) {
    const window = quality?.free_flight;
    const hasWindow = Number.isFinite(window?.start_frame) && Number.isFinite(window?.end_frame);
    const first = hasWindow ? window.start_frame : releaseFrame == null ? null : releaseFrame + 1;
    const last = hasWindow ? window.end_frame : Infinity;
    if (first == null) return null;
    const points = (frames || []).filter((frame) => frame.frame_index >= first && frame.frame_index <= last)
      .map((frame) => frame.selected_ball_observation ? { ...frame, direct: true }
        : ["csrt_confirmed_bridge", "lk_endpoint_confirmed_bridge", "temporal_interpolation", "model_supported_continuation"].includes(frame.display_ball_estimate?.source)
          ? { ...frame, center_x_px: frame.display_ball_estimate.center_x_px,
            center_y_px: frame.display_ball_estimate.center_y_px,
            bbox: frame.display_ball_estimate.bbox, direct: false } : null)
      .filter((frame) => frame && Number.isFinite(frame.center_x_px) && Number.isFinite(frame.center_y_px));
    const directCount = points.filter((point) => point.direct).length;
    if (points.length < 4 || directCount < 2) return null;
    const span = points.at(-1).frame_index - points[0].frame_index;
    if (span < 6) return null;
    const rows = points.map((point) => {
      const t = (point.frame_index - points[0].frame_index) / span;
      return { t, x: point.center_x_px, y: point.center_y_px };
    });
    const sum = (fn) => rows.reduce((total, row) => total + fn(row), 0);
    const n = rows.length;
    const st = sum((row) => row.t);
    const st2 = sum((row) => row.t ** 2);
    const determinant = n * st2 - st * st;
    if (Math.abs(determinant) < 1e-9) return null;
    const xa = (sum((row) => row.x) * st2 - sum((row) => row.t * row.x) * st) / determinant;
    const xb = (n * sum((row) => row.t * row.x) - st * sum((row) => row.x)) / determinant;
    const matrix = [
      [n, st, st2, sum((row) => row.y)],
      [st, st2, sum((row) => row.t ** 3), sum((row) => row.t * row.y)],
      [st2, sum((row) => row.t ** 3), sum((row) => row.t ** 4), sum((row) => row.t * row.t * row.y)],
    ];
    for (let column = 0; column < 3; column += 1) {
      let pivot = column;
      for (let row = column + 1; row < 3; row += 1) {
        if (Math.abs(matrix[row][column]) > Math.abs(matrix[pivot][column])) pivot = row;
      }
      if (Math.abs(matrix[pivot][column]) < 1e-9) return null;
      [matrix[column], matrix[pivot]] = [matrix[pivot], matrix[column]];
      const divisor = matrix[column][column];
      for (let k = column; k < 4; k += 1) matrix[column][k] /= divisor;
      for (let row = 0; row < 3; row += 1) {
        if (row === column) continue;
        const factor = matrix[row][column];
        for (let k = column; k < 4; k += 1) matrix[row][k] -= factor * matrix[column][k];
      }
    }
    const [ya, yb, yc] = matrix.map((row) => row[3]);
    const rms = Math.sqrt(sum((row) => (row.x - xa - xb * row.t) ** 2
      + (row.y - ya - yb * row.t - yc * row.t ** 2) ** 2) / n);
    const widths = points.map((point) => point.bbox?.[2] - point.bbox?.[0]).filter(Number.isFinite).sort((a, b) => a - b);
    const ballWidth = widths[Math.floor(widths.length / 2)] || 12;
    if (rms > Math.max(12, ballWidth * 0.65)) return null;
    const samples = Math.max(24, span + 1);
    return { points: Array.from({ length: samples }, (_, index) => {
      const t = index / (samples - 1);
      return { x: xa + xb * t, y: ya + yb * t + yc * t * t };
    }), rms, observedPoints: n, directCount, coverage: n / (span + 1), qualified: Boolean(quality?.flight_trajectory_ready) };
  }

  function evidenceSpec(code, shootingSide = "right") {
    const arm = shootingSide === "left" ? [5, 7, 9] : [6, 8, 10];
    const otherShoulder = shootingSide === "left" ? 6 : 5;
    const upper = [[5, 6], [5, 11], [6, 12], [11, 12], [arm[0], arm[1]], [arm[1], arm[2]]];
    const lower = [[11, 13], [13, 15], [12, 14], [14, 16]];
    const specs = {
      early_arm_drop: { title: "球离手后的投篮臂", segments: [[5, 6], [arm[0], arm[1]], [arm[1], arm[2]]], joints: [...arm, otherShoulder], events: ["release", "follow"], padding: 0.28, ball: true },
      chain_timing: { title: "腿部和投篮臂的先后顺序", segments: [...upper, ...lower], joints: [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], events: ["knee", "release", "elbow"], padding: 0.15, ball: true },
      screen_horizontal_motion: { title: "画面中的身体水平位移", segments: [[5, 6], [5, 11], [6, 12], [11, 12], ...lower], joints: [5, 6, 11, 12, 13, 14, 15, 16], events: ["deepest", "release"], padding: 0.18, ball: false },
      apex_timing: { title: "球离手和身体最高点", segments: [[5, 11], [6, 12], [11, 12], ...lower], joints: [5, 6, 11, 12, 13, 14, 15, 16], events: ["release", "apex"], padding: 0.18, ball: true },
      torso_change: { title: "上身姿态变化", segments: upper.slice(0, 4), joints: [5, 6, 11, 12], events: ["deepest", "release"], padding: 0.34, ball: false },
      early_ball_set: { title: "抬球与下沉顺序", segments: [...upper, ...lower], joints: [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], events: ["deepest"], padding: 0.18, ball: true },
      high_hand_preparation: { title: "举手与屈膝准备", segments: [...upper, ...lower], joints: [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], events: [], padding: 0.18, ball: false },
      ball_behind_head: { title: "球与头部的相对位置", segments: [[5, 6], [arm[0], arm[1]], [arm[1], arm[2]]], joints: [0, 5, 6, ...arm], events: ["deepest", "release"], padding: 0.32, ball: true },
      loading_torso_lean: { title: "下沉时的上身变化", segments: upper.slice(0, 4), joints: [5, 6, 11, 12], events: ["deepest"], padding: 0.38, ball: true },
      pre_release_pause: { title: "停顿与重新启动", segments: [...upper, ...lower], joints: [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], events: ["deepest", "release"], padding: 0.16, ball: true },
      late_ball_lift: { title: "身体与篮球的上升顺序", segments: [...upper, ...lower], joints: [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], events: ["deepest", "release"], padding: 0.16, ball: true },
      incomplete_arm_extension: { title: "离手后的投篮臂伸展", segments: [[5, 6], [arm[0], arm[1]], [arm[1], arm[2]]], joints: [...arm, otherShoulder], events: ["release", "follow"], padding: 0.30, ball: true },
      post_release_drift: { title: "离手后的身体移动", segments: [[5, 6], [5, 11], [6, 12], [11, 12], ...lower], joints: [5, 6, 11, 12, 13, 14, 15, 16], events: ["release", "follow"], padding: 0.18, ball: true },
      ball_path_detour: { title: "抬球路径", segments: [[5, 6], [5, 11], [6, 12], [11, 12], [arm[0], arm[1]], [arm[1], arm[2]]], joints: [0, 5, 6, 11, 12, ...arm], events: ["deepest", "release"], padding: 0.28, ball: true },
      moving_shot_context: { title: "收球、脚步与出手", segments: [...upper, ...lower], joints: [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], events: ["collection", "release"], padding: 0.16, ball: true },
      rear_view_context: { title: "背身出手与篮球路线", segments: [...upper, ...lower], joints: [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], events: ["release"], padding: 0.16, ball: true },
      front_view_context: { title: "正面出手与篮球路线", segments: [...upper, ...lower], joints: [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], events: ["release"], padding: 0.16, ball: true },
      maintain: { title: "完整投篮动作", segments: [...upper, ...lower], joints: [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], events: ["deepest", "knee", "release", "elbow", "apex"], padding: 0.15, ball: true },
    };
    const selected = specs[code] || specs.maintain;
    return {
      ...selected,
      focusSegments: selected.segments,
      focusJoints: selected.joints,
      segments: [...upper, ...lower],
      joints: [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
    };
  }

  function evidenceCrop(frames, spec) {
    const points = (frames || []).flatMap((frame) => (frame.pose?.keypoints || []).filter((point, index) => spec.joints.includes(index) && (point.confidence || 0) >= 0.25));
    if (!points.length) return null;
    let minX = Math.min(...points.map((point) => point.x));
    let maxX = Math.max(...points.map((point) => point.x));
    let minY = Math.min(...points.map((point) => point.y));
    let maxY = Math.max(...points.map((point) => point.y));
    const padding = Math.max(maxX - minX, maxY - minY) * spec.padding;
    minX -= padding;
    maxX += padding;
    minY -= padding;
    maxY += padding;
    const targetAspect = 16 / 10;
    const width = Math.max(maxX - minX, 1);
    const height = Math.max(maxY - minY, 1);
    if (width / height < targetAspect) {
      const extra = (height * targetAspect - width) / 2;
      minX -= extra;
      maxX += extra;
    } else {
      const extra = (width / targetAspect - height) / 2;
      minY -= extra;
      maxY += extra;
    }
    return { x: minX, y: minY, width: maxX - minX, height: maxY - minY };
  }

  function diagnosticMaturity(rule) {
    if (!rule) return { label: "本次观察", tone: "neutral", note: "这条建议只针对刚才这一球。" };
    if (rule.status === "PILOT_SINGLE") return {
      label: "初步判断",
      tone: "pilot",
      note: "这是初步判断。先看对应画面；如果和这一球相符，再按提示调整。",
    };
    if (rule.status === "AVAILABLE_SINGLE") return {
      label: "单球观察",
      tone: "available",
      note: "这条建议针对刚才这一球，长期习惯需要多次投篮记录。",
    };
    return { label: "条件观察", tone: "neutral", note: rule.withheldReason || "请结合当前视频条件理解这项结果。" };
  }

  function shareableReportData(report, plan, fileName = "投篮视频", userContext = {}) {
    const primary = plan?.primary || plan?.reviews?.[0] || null;
    const playerCopy = playerReport(plan);
    const secondaryItems = playerCopy.supporting.filter(item => item.code !== primary?.code || !item.code);
    const quality = report?.ball_trajectory_quality || {};
    const measurement = report?.release_measurement || {};
    const actionAvailable = report?.action_sequence?.status === "AVAILABLE" && plan?.available === true;
    const maturity = actionAvailable
      ? plan.status === "SINGLE_OBSERVATION"
        ? { label: "动作观察", tone: "neutral", note: "这球的姿态变化已经列出，是否需要调整要结合多次投篮表现。" }
        : diagnosticMaturity(primary?.rule)
      : { label: "关键动作还没看清", tone: "neutral", note: "关键动作还没看清，先保留原动作。" };
    const ballIdentity = ballIdentityStatus(report?.p_eye, report?.action_sequence);
    const releaseConfirmed = Boolean(
      actionAvailable
      && ballIdentity === "CONFIRMED"
      && Number.isFinite(report?.action_sequence?.release_frame)
      && report?.action_sequence?.release_event_status !== "UNVERIFIED_FALLBACK"
    );
    const trajectoryReady = ballIdentity === "CONFIRMED" && Boolean(quality.flight_trajectory_ready);
    return {
      title: "P-SHOT 单次投篮分析报告",
      fileName,
      sourceFingerprint: report?.analysis_provenance?.source_fingerprint || null,
      metadata: report?.metadata || {},
      userContext: normalizeUserContext(userContext),
      userContextGuidance: userContextGuidance(userContext),
      playerCopy,
      conclusion: primary ? {
        code: primary.code || null,
        title: primary.title,
        observation: primary.detail,
        impact: plan.impact,
        conditionalInference: conditionalInference(plan)?.text || null,
        ideal: plan.ideal,
        nextShot: plan.drill,
        startFrame: primary.startFrame ?? primary.frameIndex ?? null,
        endFrame: primary.endFrame ?? primary.frameIndex ?? null,
        maturity,
        rule: primary.rule ? {
          id: primary.rule.id,
          status: primary.rule.status,
          evidenceGrade: primary.rule.evidenceGrade,
          requirements: primary.rule.requirements,
        } : null,
      } : null,
      strengths: plan?.strengths || [],
      secondaryFindings: secondaryItems.map((item) => ({
        title: item.title,
        observation: item.detail,
        tip: item.tip || null,
        startFrame: item.startFrame ?? item.frameIndex ?? null,
        endFrame: item.endFrame ?? item.frameIndex ?? null,
        maturity: item.state === "observed" ? { label: "画面中能看到", tone: "neutral" }
          : item.state === "withheld" ? { label: "这次没看清", tone: "neutral" } : diagnosticMaturity(item.rule),
        ruleId: item.rule?.id || item.ruleId || null,
      })),
      evidence: {
        actionAvailable,
        releaseConfirmed,
        ballIdentity,
        trajectoryReady,
        physicalMeasurementQualified: actionAvailable && releaseConfirmed && trajectoryReady
          && report?.timing_quality?.supports_physical_timing !== false
          && report?.action_sequence?.timing_quality?.supports_physical_timing !== false
          && qualification(measurement) !== "UNQUALIFIED",
      },
      provenance: report?.analysis_provenance || {},
    };
  }

  return { reliabilityLabels, qualification, ballIdentityStatus, releaseEventLabel, failureReason, analysisSummary, coachingSummary, coachingChecklist, detectBallLoadingSequence, detectMovingShotCollectionStart, detectReleaseTrackReattachment, detectPoseViewContext, viewScopeNotice, coachPlan, coordinationV2Plan, normalizeUserContext, userContextSummary, userContextGuidance, buildCoachEvidencePackage, applyCoachDecision, coachPresentation, conditionalInference, playerReport, playerSummary, angleReportFrames, supportingSummary, referenceSummary, releaseFrameRange, poseFrameNote, prefetchEvidenceFrames, actionPhaseLabel, shotStoryboard, shotSessionSummary, shotAnalysisAngles, actionKeyframes, trackStatus, fitFlightCurve, evidenceSpec, evidenceCrop, diagnosticMaturity, shareableReportData, diagnosticCatalog: catalog };
});
