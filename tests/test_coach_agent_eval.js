"use strict";

const assert = require("node:assert/strict");
const { sourceGroup, clipNumber, selectCases } = require("../scripts/run_coach_agent_eval.js");

const videos = Array.from({ length: 15 }, (_, index) => ({ file: `SRC_P01_C${String(index + 1).padStart(3, "0")}.mp4` }));
videos.push({ file: "OTHER_P02_C004.mp4" }, { file: "OTHER_P02_C007.mp4" });
const selected = selectCases(videos, { stride: 3, maxPerGroup: 4, anchors: ["SRC_P01_C015"] });

assert.equal(sourceGroup("BV1Bb411P717_P01_C056"), "BV1Bb411P717_P01");
assert.equal(clipNumber("BV1Bb411P717_P01_C056"), 56);
assert.equal(new Set(selected.map((item) => item.stem)).size, selected.length);
assert.deepEqual(selected.filter((item) => sourceGroup(item.stem) === "SRC_P01").map((item) => clipNumber(item.stem)), [1, 4, 7, 10, 15]);
assert.equal(selected.filter((item) => sourceGroup(item.stem) === "OTHER_P02").length, 1);

console.log("Coach Agent evaluation selection checks: PASS");
