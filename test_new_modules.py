"""
单元测试和集成测试用例
测试三个功能模块：历史记录管理、病灶分割可视化、风险等级评估
"""

import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class TestHistoryManager(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from history_manager import _init_db
        _init_db()

    def setUp(self):
        from history_manager import (
            query_history, delete_record, delete_records_batch
        )
        result = query_history(user_id="test_user", page=1, page_size=1000)
        for rec in result["records"]:
            delete_record(rec["id"])

    def _make_fake_result(self, detections=None, inference_time_ms=150.0):
        return {
            "detections": detections or [],
            "num_detections": len(detections) if detections else 0,
            "original_image": None,
            "annotated_image": None,
            "inference_time": 0.15,
            "inference_time_ms": inference_time_ms,
            "model_path": "test_model.pt",
            "device": "cpu",
            "class_names": {},
        }

    def _make_fake_detection(self, class_name, confidence=0.95, bbox=None):
        if bbox is None:
            bbox = [50, 50, 200, 200]
        return {
            "class_id": 0,
            "class_name": class_name,
            "confidence": confidence,
            "confidence_pct": confidence * 100,
            "bbox": bbox,
            "bbox_x1": bbox[0],
            "bbox_y1": bbox[1],
            "bbox_x2": bbox[2],
            "bbox_y2": bbox[3],
        }

    def test_save_and_query_single_record(self):
        from history_manager import save_detection_result, query_history

        img_info = {"image_name": "test.jpg", "width": 640, "height": 480, "size_mb": 0.5}
        detections = [self._make_fake_detection("mel", 0.92)]
        result_data = self._make_fake_result(detections)

        record_id = save_detection_result(
            user_id="test_user",
            image_info=img_info,
            result_data=result_data,
            conf_threshold=0.25,
            iou_threshold=0.45,
        )
        self.assertIsNotNone(record_id)
        self.assertGreater(len(record_id), 10)

        query_result = query_history(user_id="test_user", page=1, page_size=10)
        self.assertEqual(query_result["total"], 1)
        self.assertEqual(len(query_result["records"]), 1)
        rec = query_result["records"][0]
        self.assertEqual(rec["top_detection_class"], "mel")
        self.assertEqual(rec["top_detection_confidence"], 0.92)
        self.assertEqual(rec["num_detections"], 1)
        self.assertEqual(rec["image_name"], "test.jpg")

    def test_save_multiple_detections(self):
        from history_manager import save_detection_result, query_history

        detections = [
            self._make_fake_detection("mel", 0.95, [10, 10, 100, 100]),
            self._make_fake_detection("bcc", 0.80, [150, 150, 300, 300]),
            self._make_fake_detection("nv", 0.65, [400, 50, 550, 200]),
        ]
        result_data = self._make_fake_result(detections, inference_time_ms=230.5)
        img_info = {"image_name": "multi.jpg", "width": 800, "height": 600, "size_mb": 1.2}

        record_id = save_detection_result(
            user_id="test_user",
            image_info=img_info,
            result_data=result_data,
            conf_threshold=0.25,
            iou_threshold=0.45,
        )

        from history_manager import get_record_detail
        detail = get_record_detail(record_id)
        self.assertIsNotNone(detail)
        self.assertEqual(len(detail["details"]), 3)
        self.assertEqual(detail["details"][0]["class_name"], "mel")

    def test_query_with_date_filter(self):
        from history_manager import save_detection_result, query_history

        img_info = {"image_name": "date_test.jpg", "width": 640, "height": 480, "size_mb": 0.3}
        detections = [self._make_fake_detection("nv", 0.88)]
        result_data = self._make_fake_result(detections)

        save_detection_result(
            user_id="test_user",
            image_info=img_info,
            result_data=result_data,
            conf_threshold=0.25,
            iou_threshold=0.45,
        )

        today = datetime.now().strftime("%Y-%m-%d")
        tomorrow = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
        yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")

        query_future = query_history(user_id="test_user", start_date=tomorrow)
        self.assertEqual(query_future["total"], 0)

        query_past = query_history(user_id="test_user", start_date=yesterday)
        self.assertGreaterEqual(query_past["total"], 1)

    def test_query_with_class_filter(self):
        from history_manager import save_detection_result, query_history

        img_info = {"image_name": "class_test.jpg", "width": 640, "height": 480, "size_mb": 0.4}
        detections = [self._make_fake_detection("scc", 0.90)]
        result_data = self._make_fake_result(detections)

        save_detection_result(
            user_id="test_user",
            image_info=img_info,
            result_data=result_data,
            conf_threshold=0.25,
            iou_threshold=0.45,
        )

        result = query_history(user_id="test_user", detection_class="scc")
        self.assertGreaterEqual(result["total"], 1)

        result = query_history(user_id="test_user", detection_class="nonexistent")
        self.assertEqual(result["total"], 0)

    def test_query_with_risk_filter(self):
        from history_manager import save_detection_result, query_history

        img_info = {"image_name": "risk_test.jpg", "width": 640, "height": 480, "size_mb": 0.4}
        detections = [self._make_fake_detection("mel", 0.93)]
        result_data = self._make_fake_result(detections)

        save_detection_result(
            user_id="test_user",
            image_info=img_info,
            result_data=result_data,
            conf_threshold=0.25,
            iou_threshold=0.45,
        )

        result = query_history(user_id="test_user", risk_level="极高风险（高度恶性肿瘤）")
        self.assertGreaterEqual(result["total"], 1)

    def test_pagination(self):
        from history_manager import save_detection_result, query_history

        img_info = {"image_name": "page_test.jpg", "width": 640, "height": 480, "size_mb": 0.2}

        for i in range(5):
            detections = [self._make_fake_detection("nv", 0.5 + i * 0.1)]
            result_data = self._make_fake_result(detections, inference_time_ms=100 + i * 10)
            save_detection_result(
                user_id="test_user",
                image_info=img_info,
                result_data=result_data,
                conf_threshold=0.25,
                iou_threshold=0.45,
            )

        page1 = query_history(user_id="test_user", page=1, page_size=2)
        self.assertEqual(len(page1["records"]), 2)
        self.assertGreaterEqual(page1["total_pages"], 3)

        page2 = query_history(user_id="test_user", page=2, page_size=2)
        self.assertEqual(len(page2["records"]), 2)

    def test_delete_record(self):
        from history_manager import save_detection_result, delete_record, get_record_detail

        img_info = {"image_name": "delete_test.jpg", "width": 640, "height": 480, "size_mb": 0.3}
        detections = [self._make_fake_detection("bkl", 0.70)]
        result_data = self._make_fake_result(detections)

        record_id = save_detection_result(
            user_id="test_user",
            image_info=img_info,
            result_data=result_data,
            conf_threshold=0.25,
            iou_threshold=0.45,
        )

        self.assertIsNotNone(get_record_detail(record_id))

        ok = delete_record(record_id)
        self.assertTrue(ok)

        self.assertIsNone(get_record_detail(record_id))

    def test_export_csv(self):
        from history_manager import save_detection_result, export_to_csv

        img_info = {"image_name": "export_test.jpg", "width": 640, "height": 480, "size_mb": 0.3}
        detections = [self._make_fake_detection("bcc", 0.85)]
        result_data = self._make_fake_result(detections)

        save_detection_result(
            user_id="test_user",
            image_info=img_info,
            result_data=result_data,
            conf_threshold=0.25,
            iou_threshold=0.45,
        )

        csv_data = export_to_csv(user_id="test_user")
        self.assertIsNotNone(csv_data)
        self.assertIn("记录ID", csv_data)
        self.assertIn("bcc", csv_data)

    def test_export_detailed_csv(self):
        from history_manager import save_detection_result, export_detailed_csv

        img_info = {"image_name": "detail_export.jpg", "width": 640, "height": 480, "size_mb": 0.3}
        detections = [
            self._make_fake_detection("mel", 0.95, [10, 10, 100, 100]),
            self._make_fake_detection("nv", 0.60, [200, 200, 350, 350]),
        ]
        result_data = self._make_fake_result(detections)

        record_id = save_detection_result(
            user_id="test_user",
            image_info=img_info,
            result_data=result_data,
            conf_threshold=0.25,
            iou_threshold=0.45,
        )

        csv_data = export_detailed_csv(record_id)
        self.assertIsNotNone(csv_data)
        self.assertIn("mel", csv_data)
        self.assertIn("nv", csv_data)

    def test_get_statistics(self):
        from history_manager import save_detection_result, get_statistics

        img_info = {"image_name": "stats_test.jpg", "width": 640, "height": 480, "size_mb": 0.3}
        for cls_name, conf in [("mel", 0.95), ("bcc", 0.85), ("nv", 0.70)]:
            detections = [self._make_fake_detection(cls_name, conf)]
            result_data = self._make_fake_result(detections)
            save_detection_result(
                user_id="test_user",
                image_info=img_info,
                result_data=result_data,
                conf_threshold=0.25,
                iou_threshold=0.45,
            )

        stats = get_statistics(user_id="test_user")
        self.assertGreaterEqual(stats["total_records"], 3)
        self.assertIn("class_distribution", stats)
        self.assertIn("risk_distribution", stats)
        self.assertIn("avg_detections", stats)
        self.assertIn("avg_inference_ms", stats)

    def test_save_empty_detections(self):
        from history_manager import save_detection_result, query_history

        img_info = {"image_name": "empty.jpg", "width": 640, "height": 480, "size_mb": 0.2}
        result_data = self._make_fake_result([])

        record_id = save_detection_result(
            user_id="test_user",
            image_info=img_info,
            result_data=result_data,
            conf_threshold=0.25,
            iou_threshold=0.45,
        )
        self.assertIsNotNone(record_id)

        result = query_history(user_id="test_user")
        self.assertGreaterEqual(result["total"], 1)


class TestSegmentationVisualizer(unittest.TestCase):
    def setUp(self):
        self.test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    def _make_detections(self):
        return [
            {"class_id": 5, "class_name": "mel", "confidence": 0.95,
             "confidence_pct": 95.0, "bbox": [50, 50, 200, 200],
             "bbox_x1": 50, "bbox_y1": 50, "bbox_x2": 200, "bbox_y2": 200},
            {"class_id": 1, "class_name": "bcc", "confidence": 0.80,
             "confidence_pct": 80.0, "bbox": [250, 200, 450, 380],
             "bbox_x1": 250, "bbox_y1": 200, "bbox_x2": 450, "bbox_y2": 380},
            {"class_id": 6, "class_name": "nv", "confidence": 0.65,
             "confidence_pct": 65.0, "bbox": [400, 50, 550, 180],
             "bbox_x1": 400, "bbox_y1": 50, "bbox_x2": 550, "bbox_y2": 180},
        ]

    def test_generate_segmentation_overlay(self):
        from segmentation_visualizer import generate_segmentation_overlay

        detections = self._make_detections()
        result = generate_segmentation_overlay(self.test_image, detections)

        self.assertIsNotNone(result)
        self.assertEqual(result.shape, self.test_image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_generate_overlay_with_empty_detections(self):
        from segmentation_visualizer import generate_segmentation_overlay

        result = generate_segmentation_overlay(self.test_image, [])
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(result, self.test_image)

    def test_generate_overlay_with_none_image(self):
        from segmentation_visualizer import generate_segmentation_overlay

        result = generate_segmentation_overlay(None, self._make_detections())
        self.assertIsNone(result)

    def test_generate_contour_overlay(self):
        from segmentation_visualizer import generate_contour_overlay

        detections = self._make_detections()
        result = generate_contour_overlay(self.test_image, detections)

        self.assertIsNotNone(result)
        self.assertEqual(result.shape, self.test_image.shape)

    def test_generate_side_by_side(self):
        from segmentation_visualizer import generate_side_by_side

        detections = self._make_detections()
        result = generate_side_by_side(self.test_image, detections)

        self.assertIsNotNone(result)
        self.assertGreater(result.shape[1], self.test_image.shape[1])

    def test_generate_legend_html(self):
        from segmentation_visualizer import generate_legend_html

        detections = self._make_detections()
        html = generate_legend_html(detections)

        self.assertIn("mel", html)
        self.assertIn("bcc", html)
        self.assertIn("nv", html)
        self.assertIn("图例", html)

    def test_generate_view_mode_html(self):
        from segmentation_visualizer import generate_view_mode_html

        html = generate_view_mode_html("overlay")
        self.assertIn("查看模式", html)

    def test_different_lesion_colors(self):
        from segmentation_visualizer import generate_segmentation_overlay

        detections = [
            {"class_id": 5, "class_name": "mel", "confidence": 0.9,
             "confidence_pct": 90.0, "bbox": [50, 50, 200, 200],
             "bbox_x1": 50, "bbox_y1": 50, "bbox_x2": 200, "bbox_y2": 200},
            {"class_id": 6, "class_name": "nv", "confidence": 0.7,
             "confidence_pct": 70.0, "bbox": [300, 300, 450, 420],
             "bbox_x1": 300, "bbox_y1": 300, "bbox_x2": 450, "bbox_y2": 420},
        ]
        result = generate_segmentation_overlay(self.test_image, detections)
        self.assertIsNotNone(result)

    def test_single_detection_overlay(self):
        from segmentation_visualizer import generate_segmentation_overlay

        detections = [
            {"class_id": 8, "class_name": "scc", "confidence": 0.88,
             "confidence_pct": 88.0, "bbox": [100, 100, 300, 300],
             "bbox_x1": 100, "bbox_y1": 100, "bbox_x2": 300, "bbox_y2": 300},
        ]
        result = generate_segmentation_overlay(self.test_image, detections)
        self.assertIsNotNone(result)


class TestRiskAssessor(unittest.TestCase):
    def _make_detection(self, class_name, confidence, bbox=None):
        if bbox is None:
            bbox = [50, 50, 200, 200]
        return {
            "class_id": 0,
            "class_name": class_name,
            "confidence": confidence,
            "confidence_pct": confidence * 100,
            "bbox": bbox,
            "bbox_x1": bbox[0],
            "bbox_y1": bbox[1],
            "bbox_x2": bbox[2],
            "bbox_y2": bbox[3],
        }

    def test_assess_melanoma_critical_risk(self):
        from risk_assessor import assess_risk_level, RISK_LEVEL_CRITICAL

        detections = [self._make_detection("mel", 0.98)]
        result = assess_risk_level(detections)

        self.assertEqual(result["risk_level"], RISK_LEVEL_CRITICAL)
        self.assertGreater(result["overall_score"], 80)
        self.assertEqual(result["num_detections"], 1)

    def test_assess_normal_skin_low_risk(self):
        from risk_assessor import assess_risk_level, RISK_LEVEL_LOW

        detections = [self._make_detection("normal_skin", 0.50)]
        result = assess_risk_level(detections)

        self.assertEqual(result["risk_level"], RISK_LEVEL_LOW)
        self.assertLess(result["overall_score"], 25)

    def test_assess_benign_nevus_low_risk(self):
        from risk_assessor import assess_risk_level, RISK_LEVEL_LOW

        detections = [self._make_detection("nv", 0.90, [30, 30, 80, 80])]
        result = assess_risk_level(detections)

        self.assertEqual(result["risk_level"], RISK_LEVEL_LOW)
        self.assertEqual(result["highest_class"], "nv")

    def test_assess_bcc_high_risk(self):
        from risk_assessor import assess_risk_level, RISK_LEVEL_HIGH

        detections = [self._make_detection("bcc", 0.90, [100, 100, 350, 350])]
        result = assess_risk_level(detections)

        self.assertIn(result["risk_level"], [RISK_LEVEL_HIGH, "critical"])

    def test_assess_scc_high_risk(self):
        from risk_assessor import assess_risk_level

        detections = [self._make_detection("scc", 0.92)]
        result = assess_risk_level(detections)

        self.assertIn(result["risk_level"], ["high", "critical"])

    def test_assess_akiec_medium_risk(self):
        from risk_assessor import assess_risk_level, RISK_LEVEL_MEDIUM

        detections = [self._make_detection("akiec", 0.75, [40, 40, 120, 120])]
        result = assess_risk_level(detections)

        self.assertIn(result["risk_level"], [RISK_LEVEL_MEDIUM, "high"])

    def test_assess_empty_detections(self):
        from risk_assessor import assess_risk_level, RISK_LEVEL_LOW

        result = assess_risk_level([])

        self.assertEqual(result["overall_score"], 0)
        self.assertEqual(result["num_detections"], 0)
        self.assertIn("guidance", result)

    def test_multiple_lesions_penalty(self):
        from risk_assessor import assess_risk_level

        detections = [
            self._make_detection("mel", 0.90),
            self._make_detection("bcc", 0.85),
            self._make_detection("scc", 0.80),
            self._make_detection("akiec", 0.70),
            self._make_detection("nv", 0.60),
        ]
        result = assess_risk_level(detections)

        self.assertGreater(result["multi_lesion_penalty"], 0)
        self.assertEqual(result["num_detections"], 5)

    def test_large_lesion_size_factor(self):
        from risk_assessor import assess_risk_level

        small = assess_risk_level([self._make_detection("bcc", 0.60, [15, 15, 50, 50])])
        large = assess_risk_level([self._make_detection("bcc", 0.60, [15, 15, 300, 300])])

        self.assertGreater(large["overall_score"], small["overall_score"])

    def test_confidence_affects_score(self):
        from risk_assessor import assess_risk_level

        low_conf = assess_risk_level([self._make_detection("mel", 0.30)])
        high_conf = assess_risk_level([self._make_detection("mel", 0.95)])

        self.assertGreater(high_conf["overall_score"], low_conf["overall_score"])

    def test_risk_report_html_generation(self):
        from risk_assessor import assess_risk_level, generate_risk_report_html

        detections = [self._make_detection("mel", 0.95)]
        assessment = assess_risk_level(detections)
        report_html = generate_risk_report_html(assessment)

        self.assertIsNotNone(report_html)
        self.assertIn("极高风险", report_html)
        self.assertIn("风险评分", report_html)
        self.assertIn("判定依据", report_html)

    def test_risk_report_html_no_detection(self):
        from risk_assessor import assess_risk_level, generate_risk_report_html

        assessment = assess_risk_level([])
        report_html = generate_risk_report_html(assessment)

        self.assertIsNotNone(report_html)
        self.assertIn("风险评分", report_html)

    def test_risk_report_html_none(self):
        from risk_assessor import generate_risk_report_html

        report_html = generate_risk_report_html(None)
        self.assertIn("无法生成", report_html)

    def test_risk_scale_html(self):
        from risk_assessor import generate_risk_level_scale_html

        html = generate_risk_level_scale_html(67.5)
        self.assertIsNotNone(html)
        self.assertIn("风险等级量表", html)

    def test_risk_level_config_completeness(self):
        from risk_assessor import RISK_LEVEL_CONFIG

        self.assertEqual(len(RISK_LEVEL_CONFIG), 4)
        for level in ["low", "medium", "high", "critical"]:
            self.assertIn(level, RISK_LEVEL_CONFIG)
            config = RISK_LEVEL_CONFIG[level]
            self.assertIn("label", config)
            self.assertIn("color", config)
            self.assertIn("icon", config)
            self.assertIn("score_range", config)
            self.assertIn("description", config)

    def test_factor_details_structure(self):
        from risk_assessor import assess_risk_level

        detections = [self._make_detection("mel", 0.95)]
        result = assess_risk_level(detections)

        self.assertIn("factor_details", result)
        self.assertEqual(len(result["factor_details"]), 1)
        factor = result["factor_details"][0]
        self.assertIn("class_name", factor)
        self.assertIn("class_name_zh", factor)
        self.assertIn("confidence", factor)
        self.assertIn("base_risk_score", factor)
        self.assertIn("size_factor", factor)
        self.assertIn("confidence_factor", factor)
        self.assertIn("weighted_score", factor)
        self.assertIn("malignancy_weight", factor)

    def test_guidance_content(self):
        from risk_assessor import assess_risk_level

        detections = [self._make_detection("mel", 0.95)]
        result = assess_risk_level(detections)

        guidance = result["guidance"]
        self.assertIn("title", guidance)
        self.assertIn("urgency", guidance)
        self.assertIn("actions", guidance)
        self.assertIn("follow_up", guidance)
        self.assertIn("lifestyle_tips", guidance)
        self.assertGreater(len(guidance["actions"]), 0)


class TestIntegration(unittest.TestCase):
    def test_full_pipeline_with_save_and_assess(self):
        from history_manager import (
            save_detection_result, query_history, delete_record
        )
        from risk_assessor import assess_risk_level
        from segmentation_visualizer import generate_segmentation_overlay

        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        detections = [
            {
                "class_id": 5, "class_name": "mel", "confidence": 0.95,
                "confidence_pct": 95.0, "bbox": [50, 50, 200, 200],
                "bbox_x1": 50, "bbox_y1": 50, "bbox_x2": 200, "bbox_y2": 200,
            },
            {
                "class_id": 1, "class_name": "bcc", "confidence": 0.82,
                "confidence_pct": 82.0, "bbox": [250, 200, 450, 380],
                "bbox_x1": 250, "bbox_y1": 200, "bbox_x2": 450, "bbox_y2": 380,
            },
        ]

        seg_result = generate_segmentation_overlay(test_image, detections)
        self.assertIsNotNone(seg_result)
        self.assertEqual(seg_result.shape, test_image.shape)

        risk = assess_risk_level(detections)
        self.assertIsNotNone(risk)
        self.assertEqual(risk["num_detections"], 2)

        img_info = {"image_name": "integration_test.jpg", "width": 640, "height": 480, "size_mb": 0.5}
        result_data = {
            "detections": detections,
            "num_detections": 2,
            "inference_time_ms": 200.0,
            "model_path": "test.pt",
            "device": "cpu",
        }

        record_id = save_detection_result(
            user_id="integration_test",
            image_info=img_info,
            result_data=result_data,
            conf_threshold=0.25,
            iou_threshold=0.45,
            risk_assessment=risk,
        )
        self.assertIsNotNone(record_id)

        result = query_history(user_id="integration_test", page=1, page_size=10)
        self.assertGreaterEqual(result["total"], 1)

        for rec in result["records"]:
            delete_record(rec["id"])

    def test_segmentation_with_risk_assessment_integration(self):
        from risk_assessor import assess_risk_level, generate_risk_report_html
        from segmentation_visualizer import generate_segmentation_overlay, generate_legend_html

        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        detections = [
            {
                "class_id": 5, "class_name": "mel", "confidence": 0.97,
                "confidence_pct": 97.0, "bbox": [60, 60, 250, 250],
                "bbox_x1": 60, "bbox_y1": 60, "bbox_x2": 250, "bbox_y2": 250,
            },
            {
                "class_id": 7, "class_name": "vasc", "confidence": 0.60,
                "confidence_pct": 60.0, "bbox": [300, 100, 380, 180],
                "bbox_x1": 300, "bbox_y1": 100, "bbox_x2": 380, "bbox_y2": 180,
            },
        ]

        segmentation = generate_segmentation_overlay(test_image, detections)
        legend = generate_legend_html(detections)
        risk = assess_risk_level(detections)
        report = generate_risk_report_html(risk)

        self.assertIsNotNone(segmentation)
        self.assertIn("mel", legend)
        self.assertIn("vasc", legend)
        self.assertEqual(risk["risk_level"], "critical")
        self.assertIn("极高风险", report)


if __name__ == "__main__":
    unittest.main(verbosity=2)