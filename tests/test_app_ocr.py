import sys
import types
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.modules.setdefault("streamlit", types.ModuleType("streamlit"))

import app


class ScoreOcrTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mask = np.zeros((80, 140), dtype=np.uint8)
        cv2.rectangle(self.mask, (45, 15), (90, 65), 255, thickness=-1)
        self.grayscale = np.full(self.mask.shape, 255, dtype=np.uint8)

    def scan_with_ocr(self, readings: list[str]) -> int | None:
        with patch("app.run_tesseract", side_effect=readings):
            return app.score_from_red_line(self.mask, self.grayscale, "tesseract")

    def test_recovers_full_85_when_primary_ocr_drops_first_digit(self) -> None:
        self.assertEqual(self.scan_with_ocr(["5", "85", "85"]), 85)

    def test_recovers_full_72_when_primary_ocr_drops_first_digit(self) -> None:
        self.assertEqual(self.scan_with_ocr(["2", "72", "72"]), 72)

    def test_keeps_a_genuine_single_digit_five(self) -> None:
        self.assertEqual(self.scan_with_ocr(["5", "5", "5"]), 5)

    def test_keeps_zero_as_a_valid_mark(self) -> None:
        self.assertEqual(self.scan_with_ocr(["0", "0", "0"]), 0)

    def test_accepts_complete_scores_from_zero_through_one_hundred(self) -> None:
        for score in (0, 1, 5, 8, 9, 10, 11, 21, 45, 50, 75, 80, 99, 100):
            with self.subTest(score=score):
                text = str(score)
                self.assertEqual(self.scan_with_ocr([text, text, text]), score)

    def test_returns_no_score_when_ocr_attempts_conflict(self) -> None:
        self.assertIsNone(self.scan_with_ocr(["5", "45", "75"]))

    def test_does_not_accept_a_single_digit_against_one_double_digit_reading(self) -> None:
        self.assertIsNone(self.scan_with_ocr(["5", "45", "5"]))

    def test_ocr_uses_upscaled_crop_and_digit_only_line_mode(self) -> None:
        with patch("app.run_tesseract", side_effect=["5", "5", "5"]) as run_ocr:
            app.score_from_red_line(self.mask, self.grayscale, "tesseract")

        first_call = run_ocr.call_args_list[0]
        self.assertEqual(
            first_call.args[2:],
            ("--psm", "7", "-c", "tessedit_char_whitelist=0123456789"),
        )
        self.assertEqual(first_call.args[0].shape, (198, 240))

    def test_rejects_out_of_range_numbers_without_truncating_them(self) -> None:
        self.assertEqual(app.valid_score_values(["100", "101", "178"]), [100])
        self.assertEqual(app.valid_score_values(["101", "178"]), [])

    def test_score_candidates_preserve_the_complete_number(self) -> None:
        self.assertEqual(app.score_candidates("85"), ["85"])
        self.assertEqual(app.score_candidates("21"), ["21"])
        self.assertEqual(app.score_candidates("100"), ["100"])

    def test_deskew_returns_fixed_portrait_for_large_quadrilateral(self) -> None:
        image = np.full((600, 800, 3), 255, dtype=np.uint8)
        cv2.rectangle(image, (80, 40), (720, 560), (0, 0, 0), 3)
        warped = app.deskew_cover_page(image)
        self.assertEqual(warped.shape[:2], (1600, 1200))

    def test_roster_snap_matches_nearby_admission(self) -> None:
        students = {
            "ADM-133": {"Student_Name": "David Mwangi", "Class": "Form 2 East"},
            "ADM-126": {"Student_Name": "Mercy Akinyi", "Class": "Form 3 West"},
        }
        self.assertEqual(app.snap_admission_to_roster("ADM-138", students), "ADM-133")

    def test_admission_number_fallback_recovers_confused_digits(self) -> None:
        image = np.full((200, 300, 3), 255, dtype=np.uint8)
        words = [
            {
                "text": "ADMISSION",
                "left": "20",
                "top": "50",
                "height": "20",
                "block_num": "1",
                "par_num": "1",
                "line_num": "1",
            }
        ]
        with patch("app.run_tesseract", side_effect=["ADM-I09"]):
            self.assertEqual(
                app.extract_admission_number(image, "tesseract", words),
                "ADM-109",
            )

    def test_recognize_separate_red_digit_components(self) -> None:
        mask = np.zeros((80, 140), dtype=np.uint8)
        cv2.rectangle(mask, (20, 15), (55, 65), 255, thickness=-1)
        cv2.rectangle(mask, (75, 15), (110, 65), 255, thickness=-1)
        with patch("app.run_tesseract", side_effect=["7", "2"]):
            self.assertEqual(
                app.recognize_score_components(mask, self.grayscale, "tesseract"),
                72,
            )

    def test_separate_components_are_not_mapped_by_student(self) -> None:
        mask = np.zeros((80, 140), dtype=np.uint8)
        cv2.rectangle(mask, (20, 15), (55, 65), 255, thickness=-1)
        cv2.rectangle(mask, (75, 15), (110, 65), 255, thickness=-1)
        with patch("app.run_tesseract", side_effect=["6", "8"]):
            self.assertEqual(
                app.recognize_score_components(mask, self.grayscale, "tesseract"),
                68,
            )
        with patch("app.run_tesseract", side_effect=["6", "9"]):
            self.assertEqual(
                app.recognize_score_components(mask, self.grayscale, "tesseract"),
                69,
            )

    def test_recognize_nine_and_one_when_component_ocr_is_empty(self) -> None:
        mask = np.zeros((120, 140), dtype=np.uint8)
        cv2.ellipse(mask, (45, 45), (25, 30), 0, 0, 360, 255, 8)
        cv2.rectangle(mask, (38, 68), (52, 110), 255, thickness=-1)
        cv2.rectangle(mask, (95, 15), (108, 110), 255, thickness=-1)
        grayscale = np.full(mask.shape, 255, dtype=np.uint8)
        with patch("app.run_tesseract", return_value=""):
            self.assertEqual(
                app.recognize_score_components(mask, grayscale, "tesseract"),
                91,
            )

    def test_recognize_eight_with_two_holes(self) -> None:
        mask = np.zeros((120, 140), dtype=np.uint8)
        cv2.ellipse(mask, (35, 70), (18, 35), 0, 0, 360, 255, 8)
        cv2.rectangle(mask, (32, 68), (38, 110), 255, thickness=-1)
        cv2.ellipse(mask, (95, 35), (18, 20), 0, 0, 360, 255, 8)
        cv2.ellipse(mask, (95, 85), (18, 20), 0, 0, 360, 255, 8)
        cv2.rectangle(mask, (92, 52), (98, 68), 255, thickness=-1)
        grayscale = np.full(mask.shape, 255, dtype=np.uint8)
        with patch("app.run_tesseract", side_effect=["6", "", "", "", "", ""]):
            self.assertEqual(
                app.recognize_score_components(mask, grayscale, "tesseract"),
                68,
            )

    def test_student_database_maps_added_admissions(self) -> None:
        students = app.load_students()
        self.assertEqual(
            {admission: student["Student_Name"] for admission, student in students.items()},
            {
                "ADM-101": "John Doe",
                "ADM-102": "Jane Smith",
                "ADM-103": "Alex Otieno",
                "ADM-104": "Mary Wanjiku",
                "ADM-109": "John Kamau",
                "ADM-114": "Faith Wanjiku",
                "ADM-119": "Brian Kiprop",
                "ADM-126": "Mercy Akinyi",
                "ADM-133": "David Mwangi",
                "ADM-141": "Sharon Chebet",
                "ADM-148": "Kevin Ochieng",
                "ADM-157": "Grace Njeri",
                "ADM-164": "Samuel Mutua",
                "ADM-172": "Esther Nyambura",
            },
        )

    def test_grade_boundaries(self) -> None:
        self.assertEqual(app.grade_for_score(0), "D")
        self.assertEqual(app.grade_for_score(50), "C")
        self.assertEqual(app.grade_for_score(65), "B")
        self.assertEqual(app.grade_for_score(80), "A")
        self.assertEqual(app.grade_for_score(100), "A")

    def test_prepare_ocr_image_handles_empty_arrays(self) -> None:
        empty = np.zeros((0, 0, 3), dtype=np.uint8)
        prepared = app.prepare_ocr_image(empty)
        self.assertEqual(prepared.shape, (0, 0, 3))

    def test_decode_image_rejects_unreadable_bytes(self) -> None:
        with self.assertRaisesRegex(ValueError, "decoded"):
            app.decode_image(b"not-a-real-image")

    def test_find_tesseract_checks_32_bit_windows_install(self) -> None:
        with patch("app.shutil.which", return_value=None), patch.object(
            app.Path,
            "is_file",
            autospec=True,
            side_effect=lambda path: str(path)
            == r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ):
            self.assertEqual(
                app.find_tesseract(),
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            )


if __name__ == "__main__":
    unittest.main()
