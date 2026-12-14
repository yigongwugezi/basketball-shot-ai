"""Build an explicitly oracle validation input to verify the event scorer."""

import json
from pathlib import Path

from qualify_shuttleset_event_rallies import SPLIT, qualify_match


OUTPUT = Path(__file__).with_name("shuttleset_val_oracle_time_first_hitter_parity_input_v1.json")


def main():
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    predictions = []
    for match in split["splits"]["val"]["matches"]:
        video = match["video"]
        _, rallies = qualify_match(video, include_clean=True)
        for rally in rallies:
            first = rally["events"][0]["player"]
            for index, event in enumerate(rally["events"]):
                player = first if index % 2 == 0 else ("B" if first == "A" else "A")
                predictions.append({"video": video, "frame": event["frame"],
                                    "player": player, "score": 1.0})
    output = {"dataset_commit": split["dataset_commit"], "split": "val",
              "model": "ORACLE_hit_frames_and_first_hitter_plus_parity_scorer_check",
              "predictions": predictions}
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(predictions)} oracle validation predictions to {OUTPUT}")


if __name__ == "__main__":
    main()
