"""Streamlit interface for scanning school exam cover pages."""

from __future__ import annotations

import csv
from collections import Counter
from difflib import SequenceMatcher
import hashlib
from io import BytesIO
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps


BASE_DIR = Path(__file__).resolve().parent
STUDENTS_CSV = BASE_DIR / "students_db.csv"
MAX_IMAGE_SIZE_BYTES = 20 * 1024 * 1024
MAX_OCR_DIMENSION = 2400
MAX_OCR_UPSCALE = 2.5
OCR_BUILD = "handwritten-score-v7"
SAMPLE_STUDENTS = [
    {"Admission_No": "ADM-101", "Student_Name": "John Doe", "Class": "Form 3 East"},
    {"Admission_No": "ADM-102", "Student_Name": "Jane Smith", "Class": "Form 3 West"},
    {"Admission_No": "ADM-103", "Student_Name": "Alex Otieno", "Class": "Form 3 North"},
    {"Admission_No": "ADM-104", "Student_Name": "Mary Wanjiku", "Class": "Form 3 South"},
]


def create_students_database_if_missing() -> None:
    """Create the example database when it does not exist; preserve user data."""
    if STUDENTS_CSV.exists():
        return

    with STUDENTS_CSV.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file, fieldnames=["Admission_No", "Student_Name", "Class"]
        )
        writer.writeheader()
        writer.writerows(SAMPLE_STUDENTS)


def load_students() -> dict[str, dict[str, str]]:
    """Load student records keyed by normalized admission number."""
    create_students_database_if_missing()
    required_columns = {"Admission_No", "Student_Name", "Class"}
    lookup: dict[str, dict[str, str]] = {}

    with STUDENTS_CSV.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        missing_columns = required_columns.difference(reader.fieldnames or [])
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"{STUDENTS_CSV.name} is missing required columns: {missing}")

        for row in reader:
            admission_no = normalize_admission_number(row.get("Admission_No") or "")
            if admission_no:
                lookup[admission_no] = {
                    "Student_Name": (row.get("Student_Name") or "").strip(),
                    "Class": (row.get("Class") or "").strip(),
                }
    return lookup


def normalize_admission_number(value: str) -> str | None:
    """Normalize an ADM-### or ADM### value, returning None if invalid."""
    match = re.fullmatch(r"\s*ADM\s*-?\s*(\d{3})\s*", value, re.IGNORECASE)
    return f"ADM-{match.group(1)}" if match else None


def find_tesseract() -> str:
    """Find Tesseract on PATH or in the common Windows installation folders."""
    executable = shutil.which("tesseract")
    if executable:
        return executable

    for windows_base in (
        Path(r"C:\Program Files\Tesseract-OCR"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR"),
    ):
        windows_executable = windows_base / "tesseract.exe"
        if windows_executable.is_file():
            return str(windows_executable)

    raise FileNotFoundError(
        "Tesseract OCR was not found. Streamlit Cloud installs it from "
        "packages.txt; on Windows, install Tesseract or add it to PATH."
    )


def run_tesseract(image: np.ndarray, executable: str, *config: str) -> str:
    """Run local Tesseract on an OpenCV image and return the recognized text."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
        image_path = Path(temp_file.name)

    try:
        if not cv2.imwrite(str(image_path), image):
            raise RuntimeError("Could not prepare the image for OCR.")
        result = subprocess.run(
            [executable, str(image_path), "stdout", *config],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )
        return result.stdout
    finally:
        image_path.unlink(missing_ok=True)


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode uploaded/captured bytes as a correctly oriented OpenCV BGR image."""
    if not image_bytes:
        raise ValueError("The uploaded image could not be decoded.")

    try:
        with Image.open(BytesIO(image_bytes)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            rgb_image = np.asarray(image)
    except (OSError, ValueError) as exc:
        raise ValueError("The uploaded image could not be decoded.") from exc
    return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)


def order_page_points(points: np.ndarray) -> np.ndarray:
    """Order quadrilateral corners as top-left, top-right, bottom-right, bottom-left."""
    points = points.reshape(4, 2).astype(np.float32)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)
    return np.array(
        [
            points[np.argmin(sums)],
            points[np.argmin(differences)],
            points[np.argmax(sums)],
            points[np.argmax(differences)],
        ],
        dtype=np.float32,
    )


def deskew_cover_page(image: np.ndarray) -> np.ndarray:
    """Warp a detected four-corner paper contour onto a fixed portrait canvas."""
    if image.size == 0:
        return image

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    candidates = sorted(contours, key=cv2.contourArea, reverse=True)
    for contour in candidates[:12]:
        area = cv2.contourArea(contour)
        if area < height * width * 0.20:
            break
        perimeter = cv2.arcLength(contour, True)
        approximation = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approximation) == 4:
            source = order_page_points(approximation)
            destination = np.array(
                [[0, 0], [1199, 0], [1199, 1599], [0, 1599]],
                dtype=np.float32,
            )
            transform = cv2.getPerspectiveTransform(source, destination)
            warped = cv2.warpPerspective(
                image,
                transform,
                (1200, 1600),
                flags=cv2.INTER_CUBIC,
            )
            return warped
    return image


def snap_admission_to_roster(
    admission_no: str | None,
    students: dict[str, dict[str, str]],
) -> str | None:
    """Snap a detected admission identifier to the closest roster identifier."""
    if not admission_no:
        return None
    normalized = normalize_admission_number(admission_no)
    if normalized in students:
        return normalized

    detected_digits = re.sub(r"\D", "", normalized or admission_no)
    best_admission = None
    best_similarity = 0.0
    for roster_admission in students:
        roster_digits = re.sub(r"\D", "", roster_admission)
        similarity = (
            SequenceMatcher(None, detected_digits, roster_digits).ratio()
            if detected_digits and roster_digits
            else 0.0
        )
        if similarity > best_similarity:
            best_admission = roster_admission
            best_similarity = similarity
    return best_admission if best_similarity >= 0.65 else normalized


def prepare_ocr_image(image: np.ndarray) -> np.ndarray:
    """Resize the page to a useful OCR resolution without huge Tesseract inputs."""
    if image.size == 0 or image.ndim < 2:
        return image.copy()

    height, width = image.shape[:2]
    if height == 0 or width == 0:
        return image.copy()

    max_dimension = max(height, width)
    if max_dimension == 0:
        return image.copy()

    scale = min(MAX_OCR_UPSCALE, MAX_OCR_DIMENSION / max_dimension)
    if scale == 1:
        return image
    return cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
    )


def extract_page_words(image: np.ndarray, executable: str) -> list[dict[str, str]]:
    """Read page text and bounding boxes from one Tesseract TSV pass."""
    prepared = prepare_ocr_image(image)
    grayscale = cv2.cvtColor(prepared, cv2.COLOR_BGR2GRAY)
    tsv = run_tesseract(grayscale, executable, "--psm", "6", "tsv")
    return [
        row
        for row in csv.DictReader(tsv.splitlines(), delimiter="\t")
        if row.get("text", "").strip()
    ]


def normalize_ocr_digits(value: str) -> str:
    """Correct common letter-shaped OCR substitutions in numeric identifiers."""
    substitutions = {"O": "0", "Q": "0", "I": "1", "L": "1", "|": "1"}
    return value.upper().translate(str.maketrans(substitutions))


def extract_admission_number(
    image: np.ndarray,
    executable: str,
    page_words: list[dict[str, str]] | None = None,
) -> str | None:
    """OCR the full page and locate an ADM-### identifier, correcting common OCR confusions."""
    if page_words is None:
        page_words = extract_page_words(image, executable)

    def find_in_text(text: str) -> str | None:
        for pattern in (
            r"\bADM[\s:.-]*([0-9OQIL|]{3})(?!\d)",
            r"\bAD[MHN][\s:.-]*([0-9OQIL|]{3})(?!\d)",
        ):
            for match in re.finditer(pattern, text, re.IGNORECASE):
                digits = normalize_ocr_digits(match.group(1))
                if digits.isdigit():
                    return f"ADM-{digits}"

        compact_text = re.sub(r"[^A-Z0-9]", "", text.upper())
        match = re.search(r"AD[MHN]([0-9OQIL|]{3})", compact_text)
        if match:
            digits = normalize_ocr_digits(match.group(1))
            if digits.isdigit():
                return f"ADM-{digits}"
        return None

    found = find_in_text(" ".join(word["text"] for word in page_words))
    if found:
        return found

    prepared = prepare_ocr_image(image)
    grayscale = cv2.cvtColor(prepared, cv2.COLOR_BGR2GRAY)

    admission_words = [
        word for word in page_words
        if word["text"].strip(".,:;()").upper() in {"ADMISSION", "ADM"}
    ]
    if admission_words:
        left = max(int(word["left"]) for word in admission_words)
        top = min(int(word["top"]) for word in admission_words)
        height = max(int(word["height"]) for word in admission_words)
        right = min(grayscale.shape[1], left + max(700, int(grayscale.shape[1] * 0.55)))
        bottom = min(grayscale.shape[0], top + max(120, height * 4))
        crop = grayscale[max(0, top - height):bottom, left:right]
        for psm in ("6", "7", "11"):
            retry_text = run_tesseract(
                crop,
                executable,
                "--psm",
                psm,
            )
            found = find_in_text(retry_text)
            if found:
                return found

    for psm in ("11", "6"):
        retry_text = run_tesseract(
            grayscale,
            executable,
            "--psm",
            psm,
        )
        found = find_in_text(retry_text)
        if found:
            return found
    return None


def find_score_label(
    page_words: list[dict[str, str]],
) -> tuple[str, int, int, int, int, int] | None:
    """Locate a FINAL SCORE label or a GRAND TOTAL label in page OCR results."""
    lines: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for word in page_words:
        key = (word["block_num"], word["par_num"], word["line_num"])
        lines.setdefault(key, []).append(word)

    for words in lines.values():
        line_text = [word["text"].strip(".,:;()").upper() for word in words]
        is_final_score = "FINAL" in line_text and "SCORE" in line_text
        is_grand_total = "GRAND" in line_text and "TOTAL" in line_text
        if is_final_score or is_grand_total:
            label_words = [
                word
                for word in words
                if word["text"].strip(".,:;()").upper()
                in ({"FINAL", "SCORE"} if is_final_score else {"GRAND", "TOTAL"})
            ]
            top = min(int(word["top"]) for word in label_words)
            bottom = max(
                int(word["top"]) + int(word["height"]) for word in label_words
            )
            line_height = max(int(word["height"]) for word in label_words)
            left = min(int(word["left"]) for word in words)
            right = max(int(word["left"]) + int(word["width"]) for word in words)
            kind = "final" if is_final_score else "total"
            return kind, top, bottom, line_height, left, right
    return None


def score_from_red_line(
    red_mask: np.ndarray,
    grayscale: np.ndarray,
    executable: str,
) -> int | None:
    """OCR one horizontal score line with padded, upscaled digit-only retries."""
    component_score = recognize_score_components(red_mask, grayscale, executable)
    if component_score is not None:
        return component_score

    x, y, width, height = cv2.boundingRect(red_mask)
    horizontal_padding = max(10, height // 3)
    vertical_padding = max(4, height // 12)
    x0 = max(0, x - horizontal_padding)
    x1 = min(grayscale.shape[1], x + width + horizontal_padding)
    y0 = max(0, y - vertical_padding)
    y1 = min(grayscale.shape[0], y + height + vertical_padding)
    selected_gray = grayscale[y0:y1, x0:x1]
    selected_mask = red_mask[y0:y1, x0:x1]
    enhanced_mask = cv2.morphologyEx(
        selected_mask,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8),
    )
    enhanced_mask = cv2.dilate(
        enhanced_mask, np.ones((2, 2), dtype=np.uint8), iterations=1
    )
    padded_gray = cv2.copyMakeBorder(
        selected_gray, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255
    )
    ocr_image = cv2.resize(
        padded_gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC
    )
    config = ("-c", "tessedit_char_whitelist=0123456789")
    score_text = run_tesseract(ocr_image, executable, "--psm", "7", *config)
    attempts = [valid_score_values(score_candidates(score_text))]

    red_only = np.where(enhanced_mask > 0, selected_gray, 255).astype(np.uint8)
    thresholded = cv2.threshold(
        red_only, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]
    thresholded_image = cv2.copyMakeBorder(
        thresholded, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255
    )
    thresholded_image = cv2.resize(
        thresholded_image,
        None,
        fx=2.0,
        fy=2.0,
        interpolation=cv2.INTER_CUBIC,
    )
    for psm in ("8", "13"):
        retry_text = run_tesseract(
            thresholded_image, executable, "--psm", psm, *config
        )
        attempts.append(valid_score_values(score_candidates(retry_text)))

    two_digit_votes = Counter(
        score
        for attempt in attempts
        for score in set(attempt)
        if 10 <= score <= 100
    )
    confirmed_two_digit_scores = [
        score for score, votes in two_digit_votes.items() if votes >= 2
    ]
    if len(confirmed_two_digit_scores) == 1:
        return confirmed_two_digit_scores[0]
    if len(confirmed_two_digit_scores) > 1:
        return None
    has_unconfirmed_two_digit_reading = any(two_digit_votes.values())

    single_digit_votes = Counter(
        score
        for attempt in attempts
        for score in set(attempt)
        if 0 <= score <= 9
    )
    confirmed_single_digits = [
        score for score, votes in single_digit_votes.items() if votes >= 2
    ]
    if len(confirmed_single_digits) == 1:
        recovered_score = recover_split_score(
            red_mask, grayscale, executable, [confirmed_single_digits[0]]
        )
        if recovered_score is not None:
            return recovered_score
        if has_unconfirmed_two_digit_reading:
            return None
        component_count, _, component_stats, _ = cv2.connectedComponentsWithStats(
            red_mask
        )
        minimum_area = max(20, cv2.countNonZero(red_mask) // 12)
        significant_components = sum(
            1
            for index in range(1, component_count)
            if component_stats[index, cv2.CC_STAT_AREA] >= minimum_area
        )
        if significant_components > 1:
            return None
        return confirmed_single_digits[0]
    if len(confirmed_single_digits) > 1:
        return None

    return None


def recognize_score_components(
    red_mask: np.ndarray,
    grayscale: np.ndarray,
    executable: str,
) -> int | None:
    """Recognize exactly two significant red components as separate digits."""
    if red_mask.size == 0 or grayscale.shape != red_mask.shape:
        return None

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(red_mask)
    minimum_area = max(20, cv2.countNonZero(red_mask) // 12)
    components = sorted(
        (
            (
                index,
                int(stats[index, cv2.CC_STAT_LEFT]),
                int(stats[index, cv2.CC_STAT_TOP]),
                int(stats[index, cv2.CC_STAT_WIDTH]),
                int(stats[index, cv2.CC_STAT_HEIGHT]),
            )
            for index in range(1, component_count)
            if int(stats[index, cv2.CC_STAT_AREA]) >= minimum_area
        ),
        key=lambda component: component[1],
    )
    if len(components) != 2:
        return None

    digits: list[int] = []
    for component_index, x, y, width, height in components:
        component_labels = labels[y : y + height, x : x + width]
        component_gray = grayscale[y : y + height, x : x + width]
        selected_gray = np.where(
            component_labels == component_index, component_gray, 255
        ).astype(np.uint8)
        ocr_image = cv2.copyMakeBorder(
            selected_gray, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255
        )
        ocr_image = cv2.resize(
            ocr_image,
            None,
            fx=3.0,
            fy=3.0,
            interpolation=cv2.INTER_CUBIC,
        )
        recognized_digit = None
        for psm in ("8", "7", "10"):
            text = run_tesseract(
                ocr_image,
                executable,
                "--psm",
                psm,
                "-c",
                "tessedit_char_whitelist=0123456789",
            )
            candidates = score_candidates(text)
            if candidates and len(candidates[0]) == 1 and candidates[0].isdigit():
                recognized_digit = int(candidates[0])
                break

        if recognized_digit is None:
            component_mask = (labels[y : y + height, x : x + width] == component_index).astype(np.uint8) * 255
            # Clean small OCR artifacts before topology-based classification.
            component_mask = cv2.morphologyEx(
                component_mask,
                cv2.MORPH_CLOSE,
                np.ones((3, 3), dtype=np.uint8),
            )
            contours, hierarchy = cv2.findContours(
                component_mask,
                cv2.RETR_CCOMP,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            hole_count = (
                sum(1 for index in range(len(contours)) if hierarchy[0][index][3] != -1)
                if hierarchy is not None
                else 0
            )
            if width / max(height, 1) < 0.45:
                recognized_digit = 1
            elif hole_count >= 2:
                recognized_digit = 8
            elif hole_count == 1:
                # A single enclosed loop is ambiguous (0, 6, 9). Keep OCR as
                # authoritative where it worked; without OCR, prefer 9 only
                # for tall, narrow components and 6 for compact components.
                recognized_digit = (
                    9
                    if height >= 1.35 * width
                    and width / max(height, 1) < 0.75
                    else 6
                )

        if recognized_digit is None:
            return None
        digits.append(recognized_digit)

    score = digits[0] * 10 + digits[1]
    return score if score <= 100 else None


def valid_score_values(candidates: list[str]) -> list[int]:
    """Return parsed scores in the supported 0-100 range."""
    return [
        int(candidate)
        for candidate in candidates
        if candidate.isdigit() and 0 <= int(candidate) <= 100
    ]


def recover_split_score(
    red_mask: np.ndarray,
    grayscale: np.ndarray,
    executable: str,
    single_digit_scores: list[int],
) -> int | None:
    """Recover a missed first digit when OCR independently confirms both red digits."""
    if not single_digit_scores or len(set(single_digit_scores)) != 1:
        return None

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(red_mask)
    minimum_area = max(20, cv2.countNonZero(red_mask) // 12)
    components = sorted(
        (
            (index, *map(int, stats[index]))
            for index in range(1, component_count)
            if stats[index, cv2.CC_STAT_AREA] >= minimum_area
        ),
        key=lambda component: component[1],
    )
    if len(components) != 2:
        return None

    _, first_x, first_y, first_width, first_height, _ = components[0]
    _, second_x, second_y, second_width, second_height, _ = components[1]
    if (
        first_x + first_width < second_x - 5
        or min(first_height, second_height) / max(first_height, second_height) < 0.65
    ):
        return None

    recognized_digits: list[int] = []
    for component_index, x, y, width, height, _ in components:
        component_labels = labels[y : y + height, x : x + width]
        component_gray = grayscale[y : y + height, x : x + width]
        selected_gray = np.where(
            component_labels == component_index, component_gray, 255
        )
        ocr_image = cv2.copyMakeBorder(
            selected_gray, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255
        )
        if height < 100:
            scale = min(3.0, 100 / height)
            ocr_image = cv2.resize(
                ocr_image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
            )
        text = run_tesseract(
            ocr_image,
            executable,
            "--psm",
            "8",
            "-c",
            "tessedit_char_whitelist=0123456789",
        )
        candidates = score_candidates(text)
        if not candidates or not candidates[0].isdigit() or len(candidates[0]) != 1:
            return None
        recognized_digits.append(int(candidates[0]))

    if (
        recognized_digits[1] != single_digit_scores[0]
        or not 1 <= recognized_digits[0] <= 9
    ):
        return None

    inferred_score = recognized_digits[0] * 10 + recognized_digits[1]
    return inferred_score if inferred_score <= 100 else None


def score_candidates(text: str) -> list[str]:
    """Extract score tokens, preferring the numerator when OCR sees a fraction."""
    fraction = re.search(r"(?<!\d)(\d{1,3})\s*/\s*\d{1,3}(?!\d)", text)
    if fraction:
        return [fraction.group(1)]
    return re.findall(r"(?<!\d)\d+(?!\d)", text)


def first_red_line(
    red_mask: np.ndarray, minimum_gap: int
) -> tuple[int, int] | None:
    """Find the first horizontal band of red pixels, merging tiny row gaps."""
    active_rows = np.flatnonzero(np.any(red_mask > 0, axis=1))
    if active_rows.size == 0:
        return None

    start = previous = int(active_rows[0])
    for row in active_rows[1:]:
        current = int(row)
        if current - previous > minimum_gap + 1:
            return start, previous + 1
        previous = current
    return start, previous + 1


def extract_score(
    image: np.ndarray,
    executable: str,
    page_words: list[dict[str, str]] | None = None,
) -> int | None:
    """OCR the red score, preferring the area identified by its printed label."""
    prepared = prepare_ocr_image(image)
    red_mask = extract_red_mask(prepared)
    if cv2.countNonZero(red_mask) == 0:
        return None

    grayscale = cv2.cvtColor(prepared, cv2.COLOR_BGR2GRAY)
    score_label = find_score_label(page_words or []) if page_words is not None else None
    if score_label is not None:
        label_kind, label_top, label_bottom, label_height, label_left, label_right = score_label
        if label_kind == "final":
            y0 = min(red_mask.shape[0], label_bottom + max(2, label_height // 5))
            y1 = min(
                red_mask.shape[0],
                y0 + max(8 * label_height, int(red_mask.shape[0] * 0.35)),
            )
            label_center = (label_left + label_right) // 2
            half_width = max(
                int(red_mask.shape[1] * 0.23), (label_right - label_left) // 2
            )
            x0 = max(0, label_center - half_width)
            x1 = min(red_mask.shape[1], label_center + half_width)
            roi_mask = red_mask[y0:y1, x0:x1]
            roi_gray = grayscale[y0:y1, x0:x1]
            line = first_red_line(roi_mask, max(3, label_height // 4))
            if line is None:
                line = None
            else:
                line_top, line_bottom = line
                band_mask = roi_mask[line_top:line_bottom, :]
                band_gray = roi_gray[line_top:line_bottom, :]
                score = score_from_red_line(band_mask, band_gray, executable)
                if score is not None:
                    return score
        else:
            y0 = max(0, label_top - label_height)
            y1 = min(red_mask.shape[0], label_bottom + label_height)
            red_mask = red_mask[y0:y1, :]
            grayscale = grayscale[y0:y1, :]

    if score_label is not None and score_label[0] == "total":
        return score_from_red_line(red_mask, grayscale, executable)

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(red_mask)
    candidates: list[tuple[int, int, int, int, int, int]] = []
    for index in range(1, component_count):
        x, y, width, height, area = map(int, stats[index])
        if (
            y > red_mask.shape[0] * 0.35
            and 30 <= width <= 180
            and 50 <= height <= 320
            and 500 <= area <= 40000
        ):
            candidates.append((index, x, y, width, height, area))

    candidates.sort(key=lambda component: component[1])
    for first_index, first in enumerate(candidates):
        for second in candidates[first_index + 1 :]:
            _, first_x, first_y, first_width, first_height, _ = first
            _, second_x, second_y, second_width, second_height, _ = second
            gap = second_x - (first_x + first_width)
            vertical_overlap = min(
                first_y + first_height,
                second_y + second_height,
            ) - max(first_y, second_y)
            if not (
                -30 <= gap <= 180
                and vertical_overlap >= 0.55 * min(first_height, second_height)
            ):
                continue

            left = max(0, first_x - 20)
            top = max(0, min(first_y, second_y) - 20)
            right = min(red_mask.shape[1], second_x + second_width + 20)
            bottom = min(
                red_mask.shape[0],
                max(first_y + first_height, second_y + second_height) + 20,
            )
            pair_mask = red_mask[top:bottom, left:right].copy()
            pair_gray = grayscale[top:bottom, left:right].copy()
            score = recognize_score_components(pair_mask, pair_gray, executable)
            if score is not None:
                return score

    # Without a printed score label there is no reliable way to distinguish a
    # final mark from other red annotations; OCR the whole red region as a fallback.
    x, y, width, height = cv2.boundingRect(red_mask)
    selected_mask = red_mask[y : y + height, x : x + width]
    selected_gray = grayscale[y : y + height, x : x + width]
    ocr_image = np.full_like(selected_gray, 255)
    ocr_image[selected_mask > 0] = selected_gray[selected_mask > 0]
    ocr_image = cv2.copyMakeBorder(
        ocr_image, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255
    )
    score_text = run_tesseract(
        ocr_image,
        executable,
        "--psm",
        "11",
        "-c",
        "tessedit_char_whitelist=0123456789/",
    )
    candidates = re.findall(r"(?<!\d)\d{1,3}(?!\d)", score_text)
    for candidate in candidates:
        score = int(candidate)
        if 0 <= score <= 100:
            return score
    return None


def extract_red_mask(image: np.ndarray) -> np.ndarray:
    """Isolate red pen pixels using both red hue ranges in HSV."""
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_red1 = np.array([0, 50, 50], dtype=np.uint8)
    upper_red1 = np.array([10, 255, 255], dtype=np.uint8)
    lower_red2 = np.array([170, 50, 50], dtype=np.uint8)
    upper_red2 = np.array([180, 255, 255], dtype=np.uint8)

    mask1 = cv2.inRange(hsv_image, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv_image, lower_red2, upper_red2)
    return cv2.bitwise_or(mask1, mask2)




def grade_for_score(score: int) -> str:
    """Map a valid mark to the requested letter grade."""
    if not 0 <= score <= 100:
        raise ValueError("Score must be between 0 and 100.")
    if score >= 80:
        return "A"
    if score >= 65:
        return "B"
    if score >= 50:
        return "C"
    return "D"


def scan_exam(
    image_bytes: bytes, students: dict[str, dict[str, str]]
) -> dict[str, str | int | None]:
    """Decode and scan one exam image, returning student and mark details."""
    image = deskew_cover_page(decode_image(image_bytes))
    executable = find_tesseract()
    page_words = extract_page_words(image, executable)
    detected_admission = extract_admission_number(image, executable, page_words)
    admission_no = snap_admission_to_roster(detected_admission, students)
    score = extract_score(image, executable, page_words)
    student = students.get(admission_no or "", {})
    return {
        "Admission Number": admission_no or "Not detected",
        "Student Name": student.get("Student_Name") or "Unknown Student",
        "Class": student.get("Class", ""),
        "Score": score,
        "Grade": grade_for_score(score) if score is not None else "Not detected",
    }


def display_scan_result(
    result: dict[str, str | int | None], image_digest: str
) -> None:
    """Display OCR output and a teacher-editable score preview."""
    st.subheader("Scan result")
    admission_col, name_col, score_col, grade_col = st.columns(4)
    admission_col.metric("Admission Number", result["Admission Number"])
    name_col.metric("Student Name", result["Student Name"])
    score_col.metric(
        "OCR score",
        result["Score"] if result["Score"] is not None else "Needs review",
    )
    grade_col.metric("OCR grade", result["Grade"])

    if result["Admission Number"] == "Not detected":
        st.warning("Admission number was not detected. Check the image and try again.")
    elif result["Student Name"] == "Unknown Student":
        st.warning("Admission number was not found in students_db.csv.")
    if result["Score"] is None:
        st.warning(
            "No reliable score was confirmed. Review the handwritten mark and enter it below."
        )

    review_key = f"score-review-{image_digest}"
    if review_key not in st.session_state:
        st.session_state[review_key] = (
            str(result["Score"]) if result["Score"] is not None else ""
        )
    review_value = st.text_input(
        "Confirm or correct the score (0-100)",
        key=review_key,
        max_chars=3,
    )
    if review_value:
        if not review_value.isdigit() or not 0 <= int(review_value) <= 100:
            st.error("Enter a whole-number score from 0 to 100.")
        else:
            confirmed_score = int(review_value)
            st.success(
                f"Review preview: {confirmed_score} — "
                f"grade {grade_for_score(confirmed_score)}"
            )
    st.caption("Review only: this scanner prototype does not save marks or export Excel.")
    if result["Class"]:
        st.caption(f"Class: {result['Class']}")


def main() -> None:
    st.set_page_config(page_title="School Exam Scanner MVP", page_icon="📚")
    st.title("📚 School Exam Scanner MVP")
    st.caption(f"OCR build: {OCR_BUILD}")
    st.write(
        "Upload an exam cover page or take a photo. The app reads the admission "
        "number and isolates red-ink marks using local OCR."
    )

    try:
        students = load_students()
    except (OSError, csv.Error, ValueError) as error:
        st.error(f"Could not load {STUDENTS_CSV.name}: {error}")
        st.stop()

    input_method = st.radio(
        "Choose how to provide an exam cover",
        ("Upload an image", "Use camera"),
        horizontal=True,
    )
    if input_method == "Upload an image":
        image_file = st.file_uploader(
            "Choose an exam cover image",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
        )
    else:
        image_file = st.camera_input("Take a photo of the exam cover")

    if image_file is None:
        st.info("Provide an image to scan.")
        return

    image_bytes = image_file.getvalue()
    if len(image_bytes) > MAX_IMAGE_SIZE_BYTES:
        st.error("Image is too large. Please use an image smaller than 20 MB.")
        return

    image_digest = hashlib.sha256(image_bytes).hexdigest()
    st.image(image_bytes, caption="Exam cover to scan", use_container_width=True)
    if st.button("Scan exam cover", type="primary"):
        try:
            result = scan_exam(image_bytes, students)
        except FileNotFoundError as error:
            st.error(str(error))
            return
        except subprocess.TimeoutExpired:
            st.error("Tesseract OCR took too long. Try a smaller or clearer image.")
            return
        except subprocess.CalledProcessError as error:
            details = error.stderr.strip() if error.stderr else "No Tesseract error details."
            st.error(f"Tesseract OCR failed: {details}")
            return
        except (OSError, ValueError, RuntimeError) as error:
            st.error(f"Could not process this image: {error}")
            return
        st.session_state["latest_scan_result"] = result
        st.session_state["latest_scan_digest"] = image_digest

    result = st.session_state.get("latest_scan_result")
    if (
        isinstance(result, dict)
        and st.session_state.get("latest_scan_digest") == image_digest
    ):
        display_scan_result(result, image_digest)


if __name__ == "__main__":
    main()
