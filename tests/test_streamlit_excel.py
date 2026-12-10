from datetime import datetime
from io import BytesIO
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest

from streamlit_excel import build_diagnosis_workbook


NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


@pytest.mark.parametrize("version, faiss_seconds, displayed_faiss", [
    (1, 0.0, 0.0), (2, 0.826, 0.83), (2, None, "—"),
])
def test_workbook_uses_the_task_mode_and_preserves_its_results(version, faiss_seconds, displayed_faiss):
    diagnosis = {
        "result_blocks": [{"type": "diagnosis", "items": [
            {"label": "藻斑病", "confidence": 82},
            {"label": "炭疽病", "confidence": 11},
            {"label": "葉斑病", "confidence": 7},
        ]}],
        "need_more_info": [],
    }
    references = [{"filename": "參考.jpg", "similarity": 0.9012}]
    data = {"timings": {"model_inference_seconds": 0.25, "faiss_seconds": faiss_seconds}}
    if version == 1:
        data.update(diagnosis, reference_image_index=2, similar_images=references)
    else:
        data["results"] = [
            {"image_index": 1, "status": "SUCCEEDED", "diagnosis": diagnosis, "similar_images": references},
            {"image_index": 2, "status": "FAILED", "error": {"message": "下載失敗"}},
            {"image_index": 3, "status": "SUCCEEDED", "diagnosis": {
                "need_more_info": [{"type": "image"}],
                "result_blocks": [{"type": "diagnosis", "items": [
                    {"label": "無法明確判定", "confidence": 23},
                ]}],
            }},
        ]
    export = build_diagnosis_workbook(
        data, version=version, task_id="acad_123", plant="釋迦",
        filenames=["=1+1.jpg", "第二張.jpg", "第三張.jpg"],
        confidence_threshold=40, finished_at=datetime(2026, 12, 9, 12),
        symptoms="有斑點", location="屏東縣", environment="露天",
        diagnosis_seconds=3.386,
    )

    with ZipFile(BytesIO(export)) as workbook:
        sheets = ET.fromstring(workbook.read("xl/workbook.xml")).findall(".//s:sheet", NS)
        expected_name = "v1｜多角度合併辨識" if version == 1 else "v2｜每張獨立辨識"
        assert [sheet.attrib["name"] for sheet in sheets] == [expected_name]
        sheet = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
        strings = ["".join(item.itertext()) for item in ET.fromstring(workbook.read("xl/sharedStrings.xml"))]
    assert not sheet.findall(".//s:f", NS)

    rows = []
    for row in sheet.findall(".//s:row", NS):
        cells = []
        for cell in row.findall("s:c", NS):
            value = cell.findtext("s:v", None, NS)
            if value is not None:
                cells.append(strings[int(value)] if cell.get("t") == "s" else float(value))
        if cells:
            rows.append(cells)

    header = next(i for i, row in enumerate(rows) if "判定狀態" in row)
    assert ["任務編號", "acad_123"] in rows[:header]
    assert ["信心度閾值", 0.4] in rows[:header]
    assert ["模型推論耗時（秒）", 3.39] in rows[:header]
    assert ["FAISS 索引耗時（秒）", displayed_faiss] in rows[:header]
    assert ["症狀描述", "有斑點"] in rows[:header]
    if version == 1:
        assert len(rows[header + 1:]) == 1
        assert rows[header + 1][:3] == [3, "=1+1.jpg\n第二張.jpg\n第三張.jpg", "第二張.jpg"]
    else:
        assert [row[:3] for row in rows[header + 1:]] == [
            [1, "=1+1.jpg", "模型分析完成"],
            [2, "第二張.jpg", "辨識失敗"],
            [3, "第三張.jpg", "無法明確判定"],
        ]
        assert "下載失敗" in rows[header + 2]
        assert 0.23 in rows[header + 3]
    assert rows[header + 1][-8:] == ["藻斑病", 0.82, "炭疽病", 0.11, "葉斑病", 0.07, "參考.jpg", 0.9012]
