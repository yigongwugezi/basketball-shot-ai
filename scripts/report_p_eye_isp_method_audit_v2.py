#!/usr/bin/env python3
"""Write the bounded official-method audit and V2 branch recommendation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


METHODS = [
    {
        "method": "AdaptiveISP", "paper": "NeurIPS 2024", "official_repository": "https://github.com/OpenImagingLab/AdaptiveISP",
        "checkpoint": "official LOD policy checkpoints plus bundled COCO YOLOv3 release", "license": "NO LICENSE FILE FOUND IN OFFICIAL REPOSITORY",
        "training_domain": "LOD low-light 14-bit RAW; policy optimized against repository YOLOv3 detector", "interface": "RAW -> adaptive ISP sequence -> coupled YOLOv3",
        "cpu": "not documented as an evaluation path; official setup is CUDA 11.8", "status": "NOT_DIRECTLY_USABLE",
        "reason": "policy reward and checkpoint are detector/domain coupled; fair use with release_ball_v2 requires policy training, and repository licensing is unspecified",
        "minimum_training_need": "basketball RAW/RGB pairs or a calibrated synthetic RAW path, release_ball_v2 reward, source-group train/validation split, and runtime-penalized policy training",
    },
    {
        "method": "GDIP", "paper": "ICRA 2023", "official_repository": "https://github.com/Gatedip/GDIP-Yolo",
        "checkpoint": "official RTTS and ExDark GDIP-Yolo/MGDIP-Yolo/GDIP-regularizer weights", "license": "MIT",
        "training_domain": "VOC-derived adverse images, RTTS fog, ExDark low light", "interface": "RGB -> learned gated filters -> coupled YOLO",
        "cpu": "PyTorch operations are nominally CPU-capable, but official environment/evaluation targets CUDA", "status": "NOT_DIRECTLY_USABLE",
        "reason": "enhancer gates and detector are trained end-to-end; published weights are not a detector-independent RGB preprocessor",
        "minimum_training_need": "freeze release_ball_v2, train only GDIP encoder/gates on source-group-separated ball boxes with detector loss, then validate gate-local false proposals",
    },
    {
        "method": "DynamicISP", "paper": "ICCV 2023", "official_repository": None,
        "checkpoint": None, "license": "NOT AVAILABLE (no official code located)",
        "training_domain": "RAW human detection and LOD; previous-frame detector feedback", "interface": "RAW -> five differentiable ISP stages controlled by previous detector feature",
        "cpu": "paper reports lightweight design, but no official runnable package/checkpoint was located", "status": "NOT_DIRECTLY_USABLE",
        "reason": "controller and detector require end-to-end two-frame training and there is no official implementation/checkpoint to evaluate",
        "minimum_training_need": "paired consecutive clips with causal detector features, ball boxes, and source-held-out validation; implement only if fixed local contrast later fails",
    },
    {
        "method": "IA-YOLO", "paper": "AAAI 2022", "official_repository": "https://github.com/wenyyu/Image-Adaptive-YOLO",
        "checkpoint": "official VOC fog/dark, RTTS and ExDark model bundle", "license": "Apache-2.0",
        "training_domain": "VOC synthetic fog/dark, RTTS, ExDark", "interface": "RGB -> parameter predictor + differentiable filters -> TensorFlow YOLOv3",
        "cpu": "possible in TensorFlow but not a documented performance target", "status": "NOT_DIRECTLY_USABLE",
        "reason": "checkpoint bundles the adaptive filters with a different detector/runtime and classes; extracting it as a universal enhancer is not a fair paper evaluation",
        "minimum_training_need": "freeze current detector and retrain the parameter predictor/filter path using basketball detection loss and group-held-out clips",
    },
    {
        "method": "DRL-ISP", "paper": "IROS 2022", "official_repository": "https://github.com/UkcheolShin/DRL-ISP",
        "checkpoint": "README requires CONTINUEFILE but provides no official selector checkpoint link", "license": "NO LICENSE FILE FOUND IN OFFICIAL REPOSITORY",
        "training_domain": "synthetic Bayer/RAW from DIV2K, MS COCO and KITTI; detectron2 reward", "interface": "demosaiced RAW -> iterative selection among 51 ISP tools -> task model",
        "cpu": "official stack is Python 3.7/PyTorch 1.5.1/CUDA 10.2/Ubuntu 16.04", "status": "NOT_DIRECTLY_USABLE",
        "reason": "requires individual/joint tool training plus task-specific RL selector training; no matching checkpoint and no repository license",
        "minimum_training_need": "camera-domain RAW data, individually trained tools, and a release_ball_v2-specific RL reward; unjustified while a fixed operator already wins",
    },
    {
        "method": "Zero-DCE++", "paper": "TPAMI 2021", "official_repository": "https://github.com/Li-Chongyi/Zero-DCE_extension",
        "checkpoint": "official Epoch99.pth (52,395 bytes)", "license": "CC BY-NC 4.0 / academic research only (README statement)",
        "training_domain": "zero-reference low-light enhancement; not detection-specific", "interface": "RGB -> enhanced RGB",
        "cpu": "YES; executed locally without dependency installation", "status": "DIRECT_PILOT_COMPLETED",
        "reason": "small detector-independent checkpoint and clean RGB interface made a bounded gate-local pilot fair",
        "minimum_training_need": None,
    },
    {
        "method": "DeblurGAN-v2", "paper": "ICCV 2019", "official_repository": "https://github.com/VITA-Group/DeblurGANv2",
        "checkpoint": "official GoPro InceptionResNet-v2 and MobileNet checkpoints; Inception checkpoint reported about 244 MB", "license": "BSD",
        "training_domain": "GoPro/DVD/NFS camera-motion deblurring", "interface": "RGB -> deblurred RGB",
        "cpu": "architecturally possible; official code has old dependency and checkpoint-loading assumptions", "status": "DIRECT_BUT_NOT_PILOTED",
        "reason": "a generative full-image deblurrer is poorly matched to tiny partially occluded balls, and the bounded run did not justify a 244 MB download/compatibility fork",
        "minimum_training_need": None,
    },
]


def main(router_results: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    router = load(router_results)
    strategies = router["strategies"]
    zero = strategies["zero_dce_pp_pilot"]
    fixed = strategies["fixed_contrast"]
    production = strategies["production_signal_router"]
    payload = {
        "schema_version": "P_EYE_OFFICIAL_ISP_METHOD_AUDIT_V2",
        "audit_date": "2026-09-12",
        "source_policy": "papers and author/organization repositories only; no third-party reimplementation accepted as official",
        "methods": METHODS,
        "pilot": {
            "selected": ["Zero-DCE++"],
            "not_selected": {"DeblurGAN-v2": "domain/interface risk plus large checkpoint and compatibility work; not a bounded fair test"},
            "zero_dce_pp": {
                "raw_selected_true_at_0.01": strategies["raw"]["selected_true_at_0.01"],
                "raw_plus_method_selected_true_at_0.01": zero["selected_true_at_0.01"],
                "false_gate_selections_at_0.01": zero["false_gate_selections_at_0.01"],
                "lost_raw_hits_at_0.01": zero["lost_raw_hits_at_0.01"],
                "median_cpu_ms": zero["cpu_latency_ms"]["median"],
                "decision": "NO_DETECTOR_GAIN_STOP_METHOD",
            },
        },
        "branch_decision": {
            "production_state_router": "REJECT_FOR_NOW",
            "reason": f"{production['selected_true_at_0.01']}/23 and gains only in one source group; inferior to fixed local contrast",
            "recommended_next": "MINIMAL_FIXED_LOCAL_CONTRAST_SHADOW_INTEGRATION",
            "candidate": "raw + contrast(1.25) inside 1.5D system temporal tube; choose highest-confidence gated candidate",
            "evidence": {
                "selected_true_at_0.01": fixed["selected_true_at_0.01"],
                "selected_true_at_0.15": fixed["selected_true_at_0.15"],
                "positive_source_groups": sum(
                    fixed["by_source"][source]["selected_true_at_0.01"] > strategies["raw"]["by_source"][source]["selected_true_at_0.01"]
                    for source in fixed["by_source"]
                ),
                "false_gate_selections_at_0.01": fixed["false_gate_selections_at_0.01"],
                "lost_raw_hits_at_0.01": fixed["lost_raw_hits_at_0.01"],
                "median_cpu_ms": fixed["cpu_latency_ms"]["median"],
                "raw_median_cpu_ms": strategies["raw"]["cpu_latency_ms"]["median"],
            },
            "qualification_boundary": "shadow/candidate integration recommendation only; production qualification still requires a separately authorized non-burned causal run",
        },
        "official_sources": [
            "https://proceedings.neurips.cc/paper_files/paper/2024/file/cc596a803bedc7a03a87e98c77a22efe-Paper-Conference.pdf",
            "https://github.com/OpenImagingLab/AdaptiveISP",
            "https://github.com/Gatedip/GDIP-Yolo",
            "https://openaccess.thecvf.com/content/ICCV2023/papers/Yoshimura_DynamicISP_Dynamically_Controlled_Image_Signal_Processor_for_Image_Recognition_ICCV_2023_paper.pdf",
            "https://github.com/wenyyu/Image-Adaptive-YOLO",
            "https://github.com/UkcheolShin/DRL-ISP",
            "https://github.com/Li-Chongyi/Zero-DCE_extension",
            "https://github.com/VITA-Group/DeblurGANv2",
        ],
    }
    save(output / "METHOD_AUDIT.json", payload)
    lines = [
        "# P-EYE official adaptive ISP / restoration audit V2", "",
        "Only papers and author/organization repositories were accepted as official. No third-party ports were used.", "",
        "| Method | Official code/checkpoint | License | CPU | Direct status | Why |", "|---|---|---|---|---|---|",
    ]
    for item in METHODS:
        code = ("paper only" if not item["official_repository"] else
                "code; no released checkpoint link" if item["method"] == "DRL-ISP" else
                "code + checkpoint" if item["checkpoint"] else "code")
        lines.append(f"| {item['method']} | {code} | {item['license']} | {item['cpu']} | {item['status']} | {item['reason']} |")
    lines += [
        "", "## Burned pilot", "",
        f"Zero-DCE++ was the only selected direct pilot: raw {strategies['raw']['selected_true_at_0.01']}/23 -> raw+Zero-DCE++ {zero['selected_true_at_0.01']}/23, false gate selections {zero['false_gate_selections_at_0.01']}, raw losses {zero['lost_raw_hits_at_0.01']}. Stop this method.", "",
        "DeblurGAN-v2 was not downloaded: its GoPro/DVD/NFS deblurring domain and generative output are a poor fit for tiny partially occluded balls, while the official Inception checkpoint is roughly 244 MB and needs compatibility work.", "",
        "## Branch decision", "",
        f"Reject the state router for now ({production['selected_true_at_0.01']}/23; gain concentrated in one source). Recommend **minimal fixed local-contrast shadow integration**: raw + contrast(1.25) inside the 1.5D system tube reaches {fixed['selected_true_at_0.01']}/23 across three positively affected sources, with zero false gate selections and zero raw losses. Median CPU rises from {strategies['raw']['cpu_latency_ms']['median']:.1f} ms to {fixed['cpu_latency_ms']['median']:.1f} ms.", "",
        "This is a candidate/shadow recommendation, not production qualification. No router training is justified; the next evidence should be a separately authorized causal non-burned run.",
    ]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save(output / "ARTIFACT_HASHES.json", {
        path.name: {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in sorted(output.iterdir()) if path.is_file() and path.name != "ARTIFACT_HASHES.json"
    })
    print(json.dumps(payload["branch_decision"], ensure_ascii=False, indent=2))


def self_test() -> None:
    assert len(METHODS) == 7
    assert sum(item["status"] == "DIRECT_PILOT_COMPLETED" for item in METHODS) == 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--router-results", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if not all((args.router_results, args.output)):
            parser.error("--router-results and --output are required")
        main(args.router_results, args.output)
