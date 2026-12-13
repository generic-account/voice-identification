"""Screen CLAC readings and export matched sentence clips and a review manifest."""
import argparse
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import hashlib
import json
import re
import wave

from faster_whisper import WhisperModel, decode_audio
import numpy as np
from openpyxl import load_workbook
from pypdf import PdfReader

SCRIPTED_TASKS = ("grandfather", "rainbow")
SAMPLE_RATE = 16000
START_PADDING = 0.16
END_PADDING = 0.22


def read_prompts(paper):
    table = PdfReader(paper).pages[1].extract_text()
    prompts = {}
    for task in SCRIPTED_TASKS:
        match = re.search(
            rf"{task.title()}\s+Record yourself reading the following passage:\s*“(.*?)”\s*1,832",
            table, re.DOTALL,
        )
        if match is None:
            raise ValueError(f"Could not find the {task} prompt in Table 1")
        passage = " ".join(match[1].split())
        prompts[task] = re.findall(r'.+?[.!?][”"]?(?=\s|$)', passage)
        prompts[task] = [sentence.strip() for sentence in prompts[task]]
        if len(prompts[task]) < 2:
            raise ValueError(f"Could not split the {task} prompt")
    return prompts


def tokens(text):
    text = re.sub(r"\b93\b", "ninety three", text.casefold())
    return re.findall(r"[a-z0-9]+", text)


def sentence_ranges(sentences, timed_words, duration):
    expected = []
    spans = []
    for sentence in sentences:
        first = len(expected)
        expected.extend(tokens(sentence))
        spans.append((first, len(expected)))

    observed = []
    for word in timed_words:
        if 0 <= word.start < word.end <= duration + 0.1:
            observed.extend((token, word.start, min(word.end, duration))
                            for token in tokens(word.word))
    matcher = SequenceMatcher(None, expected, [word[0] for word in observed], autojunk=False)
    aligned = {}
    for expected_start, observed_start, count in matcher.get_matching_blocks():
        for offset in range(count):
            aligned[expected_start + offset] = observed_start + offset

    ranges = []
    for first, stop in spans:
        matched = sum(i in aligned for i in range(first, stop))
        coverage = matched / (stop - first)
        item = {"coverage": round(coverage, 3)}
        if first in aligned and stop - 1 in aligned and coverage >= 0.85:
            left = aligned[first]
            right = aligned[stop - 1]
            start = observed[left][1]
            end = observed[right][2]
            within_sentence = matched / (right - left + 1)
            if end > start and within_sentence >= 0.85:
                before = (observed[left - 1][2] + start) / 2 if left else 0
                after = (end + observed[right + 1][1]) / 2 if right + 1 < len(observed) else duration
                # Preserve the aligned words even when neighboring word timestamps overlap.
                clip_start = max(0, start - START_PADDING, min(start, before))
                clip_end = min(duration, end + END_PADDING, max(end, after))
                item.update(start=round(clip_start, 3), end=round(clip_end, 3),
                            speech_start=round(start, 3), speech_end=round(end, 3))
        ranges.append(item)
    return round(matcher.ratio(), 3), ranges


def inspect_metadata(path):
    book = load_workbook(path, read_only=True, data_only=True)
    report = {"sheets": []}
    speakers = {}
    try:
        for sheet in book:
            rows = sheet.values
            headers = [str(value or "") for value in next(rows, ())]
            populated = Counter()
            locations = Counter()
            genders = Counter()
            count = 0
            for row in rows:
                if not any(value is not None for value in row):
                    continue
                count += 1
                record = dict(zip(headers, row))
                speaker = record.get("speakerID")
                country = str(record.get("worker_country") or "").strip()
                gender = str(record.get("gender") or "").strip().casefold() or None
                if speaker:
                    speakers[str(speaker)] = {
                        "worker_country": country if country and not country.startswith("None") else None,
                        "gender": gender,
                    }
                if gender:
                    genders[gender] += 1
                for title, value in zip(headers, row):
                    if not title or value is None or str(value).strip() in {"", "NA", "None", "None (None)"}:
                        continue
                    populated[title] += 1
                    if "country" in title.casefold():
                        locations[str(value).strip()] += 1
            report["sheets"].append({
                "name": sheet.title, "rows": count, "columns": headers,
                "populated": dict(populated), "country_counts": dict(locations),
                "gender_counts": dict(genders),
            })
    finally:
        book.close()
    return report, speakers


def screen(model, path, sentences, output, write_clips):
    audio = decode_audio(str(path), sampling_rate=SAMPLE_RATE)
    if not len(audio):
        raise ValueError("empty audio")
    duration = len(audio) / SAMPLE_RATE
    peak = float(np.max(np.abs(audio)))
    near_full_scale = float(np.mean(np.abs(audio) >= 0.99))
    rms = float(np.sqrt(np.mean(audio ** 2)))
    flags = []
    if peak < 0.025 or rms < 0.004:
        flags.append("quiet_audio")
    if near_full_scale >= 0.001:
        flags.append("possible_clipping")

    segments, _ = model.transcribe(audio, language="en", word_timestamps=True,
                                   vad_filter=True, condition_on_previous_text=False)
    timed_words = [word for segment in segments for word in (segment.words or [])]
    similarity, ranges = sentence_ranges(sentences, timed_words, duration)
    if similarity < 0.90:
        flags.append("script_mismatch")
    reading_usable = not flags
    if any("start" not in item for item in ranges):
        flags.append("uncertain_sentence_boundaries")

    clips = []
    for index, (sentence, item) in enumerate(zip(sentences, ranges), start=1):
        usable = reading_usable and "start" in item
        item.update(sentence=index, text=sentence, status="candidate" if usable else "review")
        if usable and write_clips:
            start = round(item["start"] * SAMPLE_RATE)
            end = round(item["end"] * SAMPLE_RATE)
            destination = output / f"sentence-{index:02}-{start}-{end}.wav"
            destination.parent.mkdir(parents=True, exist_ok=True)
            samples = np.clip(audio[start:end], -1.0, 32767 / 32768)
            with wave.open(str(destination), "wb") as clip:
                clip.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                clip.writeframes((samples * 32768).astype("<i2").tobytes())
            item["clip"] = destination.as_posix()
        clips.append(item)
    return {
        "status": "review" if flags else "candidate", "flags": flags,
        "duration_seconds": round(duration, 3), "rms": round(rms, 5),
        "peak": round(peak, 5), "near_full_scale_fraction": round(near_full_scale, 6),
        "script_similarity": similarity, "sentences": clips,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/clac"))
    parser.add_argument("--paper", type=Path, default=Path("data/clac-paper.pdf"))
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    parser.add_argument("--model", default="base.en")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--speaker", action="append")
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--us-only", action="store_true",
                        help="Use the workbook's reported worker country")
    parser.add_argument("--gender", choices=("female", "male", "other"),
                        help="Only prepare readings with this self-reported gender")
    parser.add_argument("--write-clips", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    metadata = args.input / "metadata.xlsx"
    speakers = {}
    if metadata.exists():
        report, speakers = inspect_metadata(metadata)
        (args.output / "metadata-summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    elif args.metadata_only or args.us_only or args.gender:
        parser.error(f"missing {metadata}")
    if args.metadata_only:
        return

    prompts = read_prompts(args.paper)
    sources = sorted((args.input / "grandfather").glob("spk*.wav"))
    if args.speaker:
        sources = [path for path in sources if path.stem in args.speaker]
    if args.us_only:
        sources = [path for path in sources
                   if speakers.get(path.stem, {}).get("worker_country") == "United States (US)"]
    if args.gender:
        sources = [path for path in sources
                   if speakers.get(path.stem, {}).get("gender") == args.gender]
    sources = sources[:args.limit]
    if not sources:
        parser.error("no Grandfather WAVs found")
    model = WhisperModel(args.model, device="cpu", compute_type="int8",
                         cpu_threads=4, download_root="data/models")
    totals = Counter()
    manifest_path = args.output / "readings.jsonl"
    staged_path = manifest_path.with_suffix(".jsonl.part")
    with staged_path.open("w", encoding="utf-8") as manifest:
        for grandfather in sources:
            speaker = grandfather.stem
            for task, sentences in prompts.items():
                path = args.input / task / grandfather.name
                row = {"schema_version": 1, "speaker": speaker, "task": task,
                       **speakers.get(speaker, {"worker_country": None, "gender": None}),
                       "source": path.relative_to(args.input).as_posix(),
                       "model": args.model,
                       "prompt_sha256": hashlib.sha256("\n".join(sentences).encode()).hexdigest(),
                       "has_picture_description":
                           (args.input / "cookie_theft" / grandfather.name).is_file()}
                if not path.is_file():
                    row.update(status="missing")
                else:
                    try:
                        row.update(screen(model, path, sentences,
                                          args.output / "clips" / speaker / task, args.write_clips))
                    except (ValueError, OSError) as error:
                        row.update(status="error", error=str(error))
                totals[(task, row["status"])] += 1
                manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
                manifest.flush()
    staged_path.replace(manifest_path)
    for (task, status), count in sorted(totals.items()):
        print(f"{task}: {status}={count}")


if __name__ == "__main__":
    main()
