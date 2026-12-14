const assert = require("assert");
const { frameAt, fitPoint } = require("../shot-analyzer-prototype/motion-pose.js");

const frames = [
  { frame_index: 0, pose: { keypoints: [{ name: "hip", x: 0, y: 10, confidence: .9 }] } },
  { frame_index: 2, pose: { keypoints: [{ name: "hip", x: 20, y: 30, confidence: .8 }] } },
];
const middle = frameAt(frames, 1);
assert.equal(middle.pose.keypoints[0].x, 10);
assert.equal(middle.pose.keypoints[0].y, 20);
assert.equal(middle.pose.keypoints[0].confidence, .8);
assert.deepEqual(
  fitPoint({ x: 304, y: 540 }, { width: 1600, height: 900 }, { width: 608, height: 1080 }),
  { x: 800, y: 450 },
);
console.log("motion pose interpolation: PASS");
