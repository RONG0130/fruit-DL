"""Export the Streamlit demo's completed diagnosis to an Excel workbook."""

from datetime import datetime
from io import BytesIO
from math import ceil
from unicodedata import east_asian_width

from xlsxwriter import Workbook

from streamlit_plant import get_diagnosis_items


def _ranked_values(items: list[dict], label_key: str, score_key: str, *, percent: bool = False) -> list:
    values = []
    for item in items[:3]:
        score = item.get(score_key)
        if percent and score is not None:
            score /= 100
        values.extend((item.get(label_key), score))
    return values + [None] * (6 - len(values))


def _result_values(diagnosis: dict, similar_images: list[dict]) -> list:
    uncertain = bool(diagnosis.get("need_more_info"))
    return [
        "無法明確判定" if uncertain else "模型分析完成",
        None,
        *_ranked_values(get_diagnosis_items(diagnosis), "label", "confidence", percent=True),
        *_ranked_values(similar_images, "filename", "similarity"),
    ]


def build_diagnosis_workbook(
    result: dict,
    *,
    version: int,
    task_id: str,
    plant: str,
    filenames: list[str],
    confidence_threshold: int,
    diagnosis_seconds: float | None,
    finished_at: datetime,
    symptoms: str,
    location: str,
    environment: str,
) -> bytes:
    """Create one worksheet for the completed task's diagnosis mode."""
    if version == 1:
        title = "v1｜多角度合併辨識"
        columns = [("上傳張數", 26), ("所有上傳檔名", 54), ("FAISS 查詢照片", 34)]
        reference_index = result.get("reference_image_index")
        reference_name = filenames[reference_index - 1] if reference_index is not None else None
        rows = [[len(filenames), "\n".join(filenames), reference_name,
                 *_result_values(result, result.get("similar_images", []))]]
    else:
        title = "v2｜每張獨立辨識"
        columns = [("上傳順序", 26), ("上傳檔名", 54)]
        rows = []
        for item in result["results"]:
            index = item["image_index"]
            if item["status"] == "FAILED":
                values = ["辨識失敗", item["error"]["message"]]
            else:
                values = _result_values(item["diagnosis"], item.get("similar_images", []))
            rows.append([index, filenames[index - 1], *values])

    columns += [("判定狀態", 20), ("失敗原因", 38)]
    confidence_column = len(columns) + 1
    score_label = "平均信心度" if version == 1 else "信心度"
    for rank in range(1, 4):
        columns += [(f"候選 {rank}", 22), (f"{score_label} {rank}", 17)]
    similarity_column = len(columns) + 1
    for rank in range(1, 4):
        columns += [(f"參考照 {rank} 檔名", 34), (f"相似度 {rank}", 14)]

    output = BytesIO()
    with Workbook(output, {"strings_to_formulas": False, "strings_to_urls": False}) as workbook:
        sheet = workbook.add_worksheet(title)
        text = workbook.add_format({"text_wrap": True, "valign": "vcenter"})
        header = workbook.add_format({"bold": True, "bg_color": "#E5EEE1", "valign": "vcenter"})
        percent = workbook.add_format({"num_format": "0.00%", "valign": "vcenter"})
        decimal = workbook.add_format({"num_format": "0.0000", "valign": "vcenter"})
        seconds_format = workbook.add_format({"num_format": "0.00", "valign": "vcenter"})
        date = workbook.add_format({"num_format": "yyyy-mm-dd hh:mm:ss", "valign": "vcenter"})

        metadata = [
            ("辨識完成時間（UTC+8）", finished_at.replace(tzinfo=None), date),
            ("任務編號", task_id, text),
            ("作物", plant, text),
            ("信心度閾值", confidence_threshold / 100, percent),
        ]
        search_seconds = result.get("timings", {}).get("faiss_seconds")
        for label, seconds in (("模型推論耗時（秒）", diagnosis_seconds), ("FAISS 索引耗時（秒）", search_seconds)):
            value = float(f"{seconds:.2f}") if seconds is not None else "—"
            metadata.append((label, value, seconds_format))
        for label, value in (("症狀描述", symptoms), ("地點", location), ("種植環境", environment)):
            if value.strip():
                metadata.append((label, value, text))
        for row_number, (label, value, cell_format) in enumerate(metadata):
            sheet.write(row_number, 0, label, header)
            sheet.write(row_number, 1, value, cell_format)
            if isinstance(value, str):
                _fit_text_row(sheet, row_number, ["", value], [("", 26), ("", 54)])

        table_row = len(metadata) + 1
        for col, (label, width) in enumerate(columns):
            cell_format = text
            if col in range(confidence_column, similarity_column, 2):
                cell_format = percent
            elif col in range(similarity_column, len(columns), 2):
                cell_format = decimal
            sheet.set_column(col, col, width, cell_format)
            sheet.write(table_row, col, label, header)

        for row_number, row in enumerate(rows, start=table_row + 1):
            sheet.write_row(row_number, 0, row)
            _fit_text_row(sheet, row_number, row, columns)
        sheet.freeze_panes(table_row + 1, 0)
        sheet.autofilter(table_row, 0, table_row + len(rows), len(columns) - 1)

    return output.getvalue()


def _fit_text_row(sheet, row_number: int, values: list, columns: list[tuple[str, int]]) -> None:
    lines = 1
    for value, (_, width) in zip(values, columns):
        if isinstance(value, str):
            wrapped_lines = sum(
                max(1, ceil(sum(2 if east_asian_width(char) in "WFA" else 1 for char in line) / (width - 2)))
                for line in value.split("\n")
            )
            lines = max(lines, wrapped_lines)
    if lines > 1:
        sheet.set_row(row_number, min(409, 16 * lines))
