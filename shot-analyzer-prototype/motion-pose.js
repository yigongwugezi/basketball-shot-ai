(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  root.MotionPose = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  function frameAt(frames, frameIndex, maxGap = 6) {
    const usable = frames.filter((frame) => frame?.pose?.keypoints?.length);
    if (!usable.length) return null;
    let before = null, after = null;
    for (const frame of usable) {
      if (frame.frame_index <= frameIndex) before = frame;
      if (frame.frame_index >= frameIndex) { after = frame; break; }
    }
    if (!before) return after;
    if (!after) return before;
    const gap = after.frame_index - before.frame_index;
    if (gap <= 0 || gap > maxGap) {
      return frameIndex - before.frame_index <= after.frame_index - frameIndex ? before : after;
    }
    const ratio = (frameIndex - before.frame_index) / gap;
    return {
      frame_index: frameIndex,
      pose: {
        keypoints: before.pose.keypoints.map((point, index) => {
          const next = after.pose.keypoints[index] || point;
          return {
            name: point.name,
            x: point.x + (next.x - point.x) * ratio,
            y: point.y + (next.y - point.y) * ratio,
            confidence: Math.min(point.confidence || 0, next.confidence || 0),
          };
        }),
      },
    };
  }
  function fitPoint(point, viewport, source, display = source) {
    const scale = Math.min(viewport.width / display.width, viewport.height / display.height);
    return {
      x: (viewport.width - display.width * scale) / 2 + point.x / source.width * display.width * scale,
      y: (viewport.height - display.height * scale) / 2 + point.y / source.height * display.height * scale,
    };
  }

  return { frameAt, fitPoint };
});
