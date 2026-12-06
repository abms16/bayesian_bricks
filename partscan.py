from __future__ import annotations

import csv
import json
import mimetypes
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
if not all((DATA_DIR / name).is_file() for name in (
    "colors.csv", "parts.csv", "sets.csv", "inventories.csv",
    "elements.csv", "inventory_parts.csv", "part_mappings.csv",
)):
    DATA_DIR = PROJECT_DIR / "all_downloads"
_http_local = threading.local()
HEIF_SUFFIXES = {".heic", ".heif"}


def _open_image(path: Path):
    """Open any supported photo, including HEIC, as an upright RGB image."""
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise ImportError("Install Pillow with: python -m pip install pillow") from exc

    def load(source):
        with Image.open(source) as opened:
            return ImageOps.exif_transpose(opened).convert("RGB")

    if path.suffix.lower() not in HEIF_SUFFIXES:
        return load(path)
    try:
        from pillow_heif import register_heif_opener
    except ImportError as exc:
        if not shutil.which("sips"):  # sips is built into macOS
            raise ImportError("For HEIC files run: python -m pip install pillow-heif") from exc
        with tempfile.TemporaryDirectory() as folder:
            converted = Path(folder) / "converted.jpg"
            subprocess.run(["sips", "-s", "format", "jpeg", str(path), "--out", str(converted)],
                           check=True, capture_output=True)
            return load(converted)
    register_heif_opener()
    return load(path)


def _rows(filename: str):
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path}. Set DATA_DIR to your Rebrickable CSV folder.")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        yield from csv.DictReader(file)


@lru_cache(maxsize=1)
def _color_tables():
    colors_by_id = {int(row["id"]): row["name"] for row in _rows("colors.csv")}
    colors_by_name = {name.casefold(): color_id for color_id, name in colors_by_id.items()}
    return colors_by_id, colors_by_name


@lru_cache(maxsize=1)
def _part_numbers() -> frozenset[str]:
    return frozenset(row["part_num"] for row in _rows("parts.csv"))


@lru_cache(maxsize=1)
def _lookup_tables():
    """Load the supporting tables used by the set lookup function."""
    colors_by_id, colors_by_name = _color_tables()
    parts = {row["part_num"]: row for row in _rows("parts.csv")}
    sets = {row["set_num"]: row for row in _rows("sets.csv")}

    # Use the newest inventory version for each set so versions aren't counted
    # as separate copies of the same set.
    latest_inventory: dict[str, tuple[int, int]] = {}
    for row in _rows("inventories.csv"):
        set_num = row["set_num"]
        version = int(row["version"])
        current = latest_inventory.get(set_num)
        if current is None or version > current[0]:
            latest_inventory[set_num] = (version, int(row["id"]))
    inventory_to_set = {inv_id: set_num for set_num, (_, inv_id) in latest_inventory.items()}

    # Element IDs identify a specific part/color combination in Rebrickable.
    elements = {row["element_id"]: (row["part_num"], int(row["color_id"]))
                for row in _rows("elements.csv") if row["element_id"]}
    return colors_by_id, colors_by_name, parts, sets, inventory_to_set, elements


def find_part(part_id: str | int, color: str | int | None = None,
              *, include_spares: bool = False, show_image: bool = True) -> dict[str, Any]:
    """Find a LEGO part and list the sets containing it and its quantity.

    Args:
        part_id: Rebrickable part number (for example ``"3001"``), or an
            element ID (element IDs resolve to a part and color automatically).
        color: Optional Rebrickable color name or numeric color ID. If omitted,
            all colors of the part are combined unless ``part_id`` is an element ID.
        include_spares: Include inventory rows marked as spare parts.
        show_image: Display/open the image if possible. The URL is always returned.

    Returns:
        A dictionary with part, selected color, image URL, and a list of set
        dictionaries containing set number, name, and quantity.

    The inventory CSVs are indexed in SQLite on the first lookup; subsequent
    lookups query that index. Smaller supporting tables are cached in memory.
    """
    colors_by_id, colors_by_name, parts, sets, inventory_to_set, elements = _lookup_tables()
    part_id = str(part_id).strip()
    if not part_id:
        raise ValueError("part_id cannot be empty")

    # An exact match in elements.csv means the supplied ID already determines color.
    element = elements.get(part_id)
    if element:
        part_num, element_color = element
        if color is not None:
            requested_color = _resolve_color(color, colors_by_id, colors_by_name)
            if requested_color != element_color:
                raise ValueError("The element ID already specifies a different color.")
        color_id = element_color
    else:
        part_num = part_id
        color_id = _resolve_color(color, colors_by_id, colors_by_name) if color is not None else None

    if part_num not in parts:
        raise KeyError(f"Part or element ID {part_id!r} was not found in parts.csv/elements.csv.")

    quantities, image_url = _part_inventory(part_num, color_id, include_spares)

    set_results = []
    for set_num, quantity in quantities.items():
        set_info = sets.get(set_num, {})
        set_results.append({
            "set_num": set_num,
            "name": set_info.get("name", ""),
            "year": set_info.get("year", ""),
            "quantity": quantity,
        })
    set_results.sort(key=lambda item: item["set_num"])

    result = {
        "part_num": part_num,
        "part_name": parts[part_num]["name"],
        "color_id": color_id,
        "color_name": colors_by_id.get(color_id) if color_id is not None else None,
        "image_url": image_url or None,
        "sets": set_results,
    }

    if show_image and image_url:
        _display_image(image_url)
    return result


@lru_cache(maxsize=2048)
def _part_inventory(part_num: str, color_id: int | None,
                    include_spares: bool) -> tuple[dict[str, int], str]:
    """Query the cached SQLite index instead of rescanning the large CSV."""
    inventory_to_set = _lookup_tables()[4]
    index_path = _ensure_inventory_index(inventory_to_set)
    quantity_column = "quantity_with_spares" if include_spares else "quantity"
    if color_id is None:
        query = (f"SELECT set_num, SUM({quantity_column}), MAX(image_url) "
                 "FROM part_usage WHERE part_num = ? GROUP BY set_num")
        params = (part_num,)
    else:
        query = (f"SELECT set_num, SUM({quantity_column}), MAX(image_url) "
                 "FROM part_usage WHERE part_num = ? AND color_id = ? GROUP BY set_num")
        params = (part_num, color_id)

    quantities: dict[str, int] = {}
    image_url = ""
    with sqlite3.connect(index_path) as connection:
        for set_num, quantity, found_image in connection.execute(query, params):
            if quantity:
                quantities[set_num] = int(quantity)
            if not image_url and found_image:
                image_url = found_image
    return quantities, image_url


def _ensure_inventory_index(inventory_to_set: dict[int, str]) -> Path:
    """Build a compact, refreshable index of latest-version part inventories."""
    # File size and modification time let us reuse the database until either
    # source CSV changes. Build to a temporary path so an interrupted build
    # cannot leave a half-written index in place.
    source_files = [DATA_DIR / "inventory_parts.csv", DATA_DIR / "inventories.csv"]
    signatures = [(path.name, path.stat().st_size, path.stat().st_mtime_ns) for path in source_files]
    index_path = DATA_DIR / "partscan_index.sqlite3"
    if index_path.exists():
        try:
            with sqlite3.connect(index_path) as connection:
                cached = connection.execute(
                    "SELECT filename, size, mtime_ns FROM source_files ORDER BY filename"
                ).fetchall()
            if cached == sorted(signatures):
                return index_path
        except sqlite3.DatabaseError:
            # A partial or older cache is disposable; rebuild it below.
            pass

    temp_path = DATA_DIR / "partscan_index.building.sqlite3"
    temp_path.unlink(missing_ok=True)
    connection = sqlite3.connect(temp_path)
    try:
        connection.execute("PRAGMA journal_mode = OFF")
        connection.execute("PRAGMA synchronous = OFF")
        connection.execute(
            "CREATE TABLE part_usage ("
            "part_num TEXT NOT NULL, color_id INTEGER NOT NULL, set_num TEXT NOT NULL, "
            "quantity INTEGER NOT NULL, quantity_with_spares INTEGER NOT NULL, image_url TEXT, "
            "PRIMARY KEY (part_num, color_id, set_num))"
        )
        connection.execute("CREATE TABLE source_files (filename TEXT, size INTEGER, mtime_ns INTEGER)")
        connection.executemany("INSERT INTO source_files VALUES (?, ?, ?)", signatures)
        upsert = (
            "INSERT INTO part_usage VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(part_num, color_id, set_num) DO UPDATE SET "
            "quantity = quantity + excluded.quantity, "
            "quantity_with_spares = quantity_with_spares + excluded.quantity_with_spares, "
            "image_url = COALESCE(part_usage.image_url, excluded.image_url)"
        )
        batch = []
        with connection:
            for row in _rows("inventory_parts.csv"):
                set_num = inventory_to_set.get(int(row["inventory_id"]))
                if set_num is None:
                    continue
                quantity = int(row["quantity"])
                is_spare = row["is_spare"].strip().casefold() == "true"
                batch.append((
                    row["part_num"], int(row["color_id"]), set_num,
                    0 if is_spare else quantity, quantity,
                    row["img_url"].strip() or None,
                ))
                if len(batch) >= 10_000:
                    connection.executemany(upsert, batch)
                    batch.clear()
            if batch:
                connection.executemany(upsert, batch)
        connection.close()
        temp_path.replace(index_path)
    except Exception:
        connection.close()
        temp_path.unlink(missing_ok=True)
        raise
    return index_path


def find_part_from_image(image_path: str | Path, *, candidate_rank: int = 0,
                         min_similarity: float = 0.35, show_image: bool = True) -> dict[str, Any]:
    """Recognize a part photo with Brickognize, then search local set inventories.

    The image file is uploaded to Brickognize's public recognition API. The
    Brickognize candidate ID is translated from BrickLink to Rebrickable using
    ``part_mappings.csv``. Set ``candidate_rank`` to select another recognized
    candidate when the first one is not the right part.

    Returns recognition candidate details and the result from :func:`find_part`.
    """
    path = Path(image_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    if candidate_rank < 0:
        raise ValueError("candidate_rank must be zero or greater")
    if not 0 <= min_similarity <= 1:
        raise ValueError("min_similarity must be between 0 and 1")

    if path.suffix.lower() in HEIF_SUFFIXES:
        # Send a JPEG copy; the original file is left untouched.
        buffer = BytesIO()
        _open_image(path).save(buffer, format="JPEG", quality=92)
        recognition = _brickognize(buffer.getvalue(), path.stem + ".jpg", "image/jpeg")
    else:
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        recognition = _brickognize(path.read_bytes(), path.name, content_type)
    return _lookup_recognized_part(recognition, candidate_rank, min_similarity, show_image)


def _brickognize(image_bytes: bytes, filename: str, content_type: str) -> dict[str, Any]:
    # Ask the service for its full ranked list; similarity filtering happens
    # locally so all hypotheses remain available for the POMDP output.
    url = "https://api.brickognize.com/predict/parts/"
    params = {
        "predict_color": "true", "top_k_items": 50, "top_k_colors": 50,
        "min_similarity_items": 0, "min_similarity_colors": 0,
    }
    try:
        import requests
    except ImportError:
        requests = None
    if requests is not None:
        session = getattr(_http_local, "session", None)
        if session is None:
            session = requests.Session()
            _http_local.session = session
        try:
            response = session.post(
                url,
                params=params,
                files={"query_image": (Path(filename).name, image_bytes, content_type)},
                timeout=60,
            )
            response.raise_for_status()
            return response.json()
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            details = exc.response.text if exc.response is not None else str(exc)
            raise RuntimeError(f"Brickognize returned HTTP {status}: {details}") from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"Could not reach Brickognize: {exc}") from exc

    boundary = "----partscan-brickognize-boundary"
    body = b"".join([
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="query_image"; filename="{Path(filename).name}"\r\n'.encode(),
        f"Content-Type: {content_type}\r\n\r\n".encode(),
        image_bytes,
        f"\r\n--{boundary}--\r\n".encode(),
    ])
    request = Request(
        "https://api.brickognize.com/predict/parts/?predict_color=true&top_k_items=50&top_k_colors=50"
        "&min_similarity_items=0&min_similarity_colors=0",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            recognition = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Brickognize returned HTTP {exc.code}: {details}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach Brickognize: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Brickognize returned an invalid JSON response") from exc
    return recognition


def _lookup_recognized_part(recognition: dict[str, Any], candidate_rank: int,
                            min_similarity: float, show_image: bool) -> dict[str, Any]:
    # Keep only part hypotheses above the requested threshold, then use the
    # chosen candidate or the next mappable candidate for the inventory lookup.
    candidates = [item for item in recognition.get("items", [])
                  if item.get("type") in (None, "part")
                  and float(item.get("score", 0)) >= min_similarity]
    if candidate_rank >= len(candidates):
        raise LookupError(
            f"No recognized part candidate at rank {candidate_rank}. "
            f"{len(candidates)} candidates met the similarity threshold {min_similarity}."
        )
    candidate = candidates[candidate_rank]
    part_num = None
    for candidate in candidates[candidate_rank:]:
        part_num = _rebrickable_part_num(str(candidate.get("id", "")))
        if part_num is not None:
            break
    if part_num is None:
        raise LookupError(
            "Brickognize returned candidates, but none of their IDs map to a "
            "Rebrickable part in part_mappings.csv."
        )

    predicted_color = _predicted_color(recognition)
    result = find_part(part_num, color=predicted_color, show_image=show_image)
    return {
        "recognition": {
            "name": candidate.get("name"),
            "brickognize_id": candidate.get("id"),
            "score": candidate.get("score"),
            "candidate_image_url": candidate.get("img_url"),
            "color": predicted_color,
            "bounding_box": recognition.get("bounding_box"),
            "part_candidates": _part_candidate_data(recognition),
            "color_candidates": _color_candidate_data(recognition),
        },
        "part_search": result,
    }


def _recognition_record(recognition: dict[str, Any], min_similarity: float) -> dict[str, Any] | None:
    """Build the compact POMDP record without querying set inventories."""
    eligible = [item for item in recognition.get("items", [])
                if item.get("type") in (None, "part")
                and float(item.get("score", 0)) >= min_similarity]
    if not eligible:
        return None
    selected = eligible[0]
    part_candidates = _part_candidate_data(recognition, map_rebrickable=False)
    if part_candidates:
        selected_id = str(part_candidates[0].get("brickognize_id", ""))
        part_candidates[0]["rebrickable_part_num"] = _rebrickable_part_num(selected_id) if selected_id else None
    return {
        "recognition": {
            "name": selected.get("name"),
            "brickognize_id": selected.get("id"),
            "score": selected.get("score"),
            "color": _predicted_color(recognition),
            "bounding_box": recognition.get("bounding_box"),
            "part_candidates": part_candidates,
            "color_candidates": _color_candidate_data(recognition),
        }
    }


def _part_candidate_data(recognition: dict[str, Any], *, map_rebrickable: bool = True) -> list[dict[str, Any]]:
    """Preserve every part hypothesis returned by Brickognize."""
    candidates = []
    for rank, item in enumerate(recognition.get("items", []), start=1):
        brickognize_id = str(item.get("id", ""))
        candidate = {
            "rank": rank,
            "brickognize_id": brickognize_id,
            "name": item.get("name"),
            "type": item.get("type"),
            "confidence": item.get("score"),
        }
        if map_rebrickable:
            candidate["rebrickable_part_num"] = _rebrickable_part_num(brickognize_id) if brickognize_id else None
        candidates.append(candidate)
    return candidates


def _color_candidate_data(recognition: dict[str, Any]) -> list[dict[str, Any]]:
    """Preserve every color hypothesis and map known names to Rebrickable IDs."""
    colors_by_name = _color_tables()[1]
    candidates = []
    for rank, item in enumerate(recognition.get("colors", []), start=1):
        name = str(item.get("name", "")).strip()
        candidates.append({
            "rank": rank,
            "brickognize_color_id": item.get("id"),
            "name": name or None,
            "rebrickable_color_id": colors_by_name.get(name.casefold()) if name else None,
            "confidence": item.get("score"),
        })
    return candidates


def _normalize_image_path(image_path: str | Path) -> Path:
    value = str(image_path).strip()
    if value.startswith("& "):
        value = value[2:].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1]
    return Path(value).expanduser()


def find_parts_from_image(image_path: str | Path, *, max_parts: int = 40,
                          min_similarity: float = 0.35) -> dict[str, Any]:
    """Identify pieces in a photo and retain each returned candidate list.

    Foreground segmentation creates individual crops when possible. Small
    groups of crops are scanned iteratively: after recognizing a piece, its
    bounding box is whitened so Brickognize can reveal another piece beneath
    it. Fallback overlapping tiles are used when segmentation finds nothing.
    Requests within each scan round run concurrently.
    """
    if max_parts < 1 or not 0 <= min_similarity <= 1:
        raise ValueError("max_parts must be positive and min_similarity must be between 0 and 1")
    path = _normalize_image_path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise ImportError("Install Pillow with: python -m pip install pillow") from exc

    started = time.perf_counter()
    image = _open_image(path)
    crop_boxes, iterative_crops = _find_object_crops(image, max_parts)
    found = []
    found_boxes = []
    active = {
        index: {"box": box, "image": image.crop(box), "seen": set()}
        for index, box in enumerate(crop_boxes, start=1)
    }
    # Bound iterative calls if Brickognize keeps returning the same region.
    request_budget = max_parts + len(active) * 2
    completed_requests = 0
    print("Estimated scan progress: 0%", end="\r", flush=True)
    with ThreadPoolExecutor(max_workers=min(8, len(active) or 1)) as pool:
        while active and request_budget > 0 and len(found) < max_parts:
            batch = []
            for index, state in active.items():
                # Keep upload payloads reasonably small without changing the
                # source image used to translate recognition boxes.
                crop = state["image"].copy()
                crop.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
                buffer = BytesIO()
                crop.save(buffer, format="JPEG", quality=82)
                batch.append((index, state["box"], buffer.getvalue()))

            def recognize(entry):
                index, box, payload = entry
                response = _brickognize(payload, f"piece_{index}.jpg", "image/jpeg")
                return index, box, response

            responses = list(pool.map(recognize, batch))
            request_budget -= len(responses)
            completed_requests += len(responses)
            for index, crop_box, response in responses:
                state = active.get(index)
                if state is None:
                    continue
                x0, y0, x1, y1 = crop_box
                working = state["image"]
                crop_width, crop_height = working.size
                bbox = response.get("bounding_box") or {}
                if not response.get("items") or not bbox:
                    active.pop(index, None)
                    continue
                # Brickognize reports boxes in the uploaded image's coordinate
                # space; scale them back to the original crop dimensions.
                scale_x = crop_width / float(bbox.get("image_width", crop_width) or crop_width)
                scale_y = crop_height / float(bbox.get("image_height", crop_height) or crop_height)
                left = max(0, int(float(bbox.get("left", 0)) * scale_x))
                top = max(0, int(float(bbox.get("upper", 0)) * scale_y))
                right = min(crop_width, int(float(bbox.get("right", crop_width)) * scale_x))
                bottom = min(crop_height, int(float(bbox.get("lower", crop_height)) * scale_y))
                local_box = (left, top, right, bottom)
                if right <= left or bottom <= top or local_box in state["seen"]:
                    active.pop(index, None)
                    continue
                state["seen"].add(local_box)
                absolute_box = (x0 + left, y0 + top, x0 + right, y0 + bottom)
                area = max(1, (absolute_box[2] - absolute_box[0]) * (absolute_box[3] - absolute_box[1]))
                duplicate = False
                # Overlapping source crops can discover the same physical
                # piece, so suppress boxes that substantially overlap.
                for other in found_boxes:
                    overlap = max(0, min(absolute_box[2], other[2]) - max(absolute_box[0], other[0])) * max(
                        0, min(absolute_box[3], other[3]) - max(absolute_box[1], other[1])
                    )
                    other_area = max(1, (other[2] - other[0]) * (other[3] - other[1]))
                    if overlap / min(area, other_area) >= 0.55:
                        duplicate = True
                        break
                record = None if duplicate else _recognition_record(response, min_similarity)
                if record is not None:
                    record["recognition"]["bounding_box"] = {
                        "left": absolute_box[0], "upper": absolute_box[1],
                        "right": absolute_box[2], "lower": absolute_box[3],
                    }
                    found.append(record)
                    found_boxes.append(absolute_box)

                if not iterative_crops or len(found) >= max_parts:
                    active.pop(index, None)
                    continue
                # Remove the recognized piece from this working crop; the next
                # round can then identify another piece in the same region.
                pad_x, pad_y = max(5, (right - left) // 25), max(5, (bottom - top) // 25)
                ImageDraw.Draw(working).rectangle(
                    (max(0, left - pad_x), max(0, top - pad_y),
                     min(crop_width, right + pad_x), min(crop_height, bottom + pad_y)),
                    fill="white",
                )
            finished = not active or len(found) >= max_parts or request_budget <= 0
            percent = 100 if finished else min(
                99, round(100 * completed_requests / (completed_requests + len(active)))
            )
            suffix = "\n" if finished else "\r"
            print(f"Estimated scan progress: {percent}%", end=suffix, flush=True)
    if not active and completed_requests == 0:
        print("Estimated scan progress: 100%")
    total_seconds = time.perf_counter() - started
    return {
        "source": "Brickognize",
        "image_name": path.name,
        "detected_pieces": found,
        "runtime_seconds": round(total_seconds, 3),
    }


def _find_object_crops(image, max_parts: int) -> tuple[list[tuple[int, int, int, int]], bool]:
    """Return crop boxes and whether each crop should be scanned iteratively.

    OpenCV separates foreground regions against the image border color. If
    that segmentation is unavailable or finds no usable regions, four
    slightly overlapping quadrants provide a robust fallback.
    """
    try:
        import cv2
        import numpy as np

        small = image.copy()
        small.thumbnail((1000, 1000))
        pixels = np.asarray(small)
        border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1])).astype(np.float32)
        background = np.median(border, axis=0)
        distance = np.linalg.norm(pixels.astype(np.float32) - background, axis=2)
        mask = (distance > 35).astype(np.uint8) * 255
        kernel = np.ones((5, 5), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = max(150, int(mask.size * 0.0005))
        sx, sy = image.width / small.width, image.height / small.height
        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w * h < min_area or w * h > mask.size * 0.85:
                continue
            pad_x, pad_y = max(10, int(w * 0.15)), max(10, int(h * 0.15))
            boxes.append((
                max(0, int((x - pad_x) * sx)), max(0, int((y - pad_y) * sy)),
                min(image.width, int((x + w + pad_x) * sx)),
                min(image.height, int((y + h + pad_y) * sy)),
            ))
        if boxes:
            boxes.sort(key=lambda b: (b[1], b[0]))
            # A few regions may contain multiple touching/nearby pieces, so
            # keep scanning those crops after masking each recognized box.
            return boxes[:max_parts], len(boxes) < min(8, max_parts)
    except ImportError:
        pass

    mid_x, mid_y = image.width // 2, image.height // 2
    pad_x, pad_y = max(1, image.width // 20), max(1, image.height // 20)
    boxes = [
        (0, 0, min(image.width, mid_x + pad_x), min(image.height, mid_y + pad_y)),
        (max(0, mid_x - pad_x), 0, image.width, min(image.height, mid_y + pad_y)),
        (0, max(0, mid_y - pad_y), min(image.width, mid_x + pad_x), image.height),
        (max(0, mid_x - pad_x), max(0, mid_y - pad_y), image.width, image.height),
    ]
    return boxes[:max_parts], True


@lru_cache(maxsize=1)
def _bricklink_part_map() -> dict[str, str]:
    return {
        row["ext_id"]: row["part_num"]
        for row in _rows("part_mappings.csv")
        if row["ext_system"].upper() == "BL" and row["is_import_id"].casefold() == "true"
    }


def _rebrickable_part_num(bricklink_id: str) -> str | None:
    mapped = _bricklink_part_map().get(bricklink_id)
    if mapped:
        return mapped
    # Some Brickognize IDs are already Rebrickable part numbers.
    if bricklink_id in _part_numbers():
        return bricklink_id
    return None


def _predicted_color(recognition: dict[str, Any]) -> str | None:
    """Read an optional Brickognize color prediction, matching our local colors by name."""
    colors = recognition.get("colors") or []
    if not colors or not isinstance(colors[0], dict):
        return None
    name = str(colors[0].get("name", "")).strip()
    if not name:
        return None
    known = _color_tables()[1]
    return name if name.casefold() in known else None


def _resolve_color(color: str | int, colors_by_id: dict[int, str],
                   colors_by_name: dict[str, int]) -> int:
    try:
        color_id = int(color)
    except (TypeError, ValueError):
        color_id = colors_by_name.get(str(color).strip().casefold())
        if color_id is None:
            raise ValueError(f"Unknown color {color!r}. Use a Rebrickable color name or ID.") from None
    if color_id not in colors_by_id:
        raise ValueError(f"Unknown Rebrickable color ID {color_id}.")
    return color_id


def _display_image(url: str) -> None:
    """Show the image in a notebook, or open its URL in a desktop browser."""
    try:
        from IPython.display import Image, display
        display(Image(url=url))
    except ImportError:
        print(f"Part image: {url}")


def show_all_colors(output_file: str | Path = "lego_colors.svg") -> Path:
    """Create and display a labeled visual swatch of every color in colors.csv.

    The SVG is self-contained and opens in any modern browser. The returned
    path points to the generated image file.
    """
    colors = list(_rows("colors.csv"))
    cell_w, cell_h = 210, 72
    columns = 4
    rows = (len(colors) + columns - 1) // columns
    width, height = columns * cell_w, rows * cell_h
    # SVG keeps this visual self-contained and avoids requiring a plotting
    # package just to inspect the Rebrickable color palette.
    chunks = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#222}.name{font-size:14px;font-weight:600}'
        '.meta{font-size:11px;fill:#555}</style>',
    ]
    for index, color in enumerate(colors):
        x, y = (index % columns) * cell_w, (index // columns) * cell_h
        rgb = color["rgb"].strip().lstrip("#")
        if len(rgb) != 6 or any(char not in "0123456789abcdefABCDEF" for char in rgb):
            rgb = "CCCCCC"
        chunks.extend([
            f'<rect x="{x + 5}" y="{y + 5}" width="58" height="58" rx="4" '
            f'fill="#{rgb}" stroke="#888"/>',
            f'<text class="name" x="{x + 72}" y="{y + 29}">{_xml_escape(color["name"])}</text>',
            f'<text class="meta" x="{x + 72}" y="{y + 48}">ID {color["id"]} · #{rgb.upper()}</text>',
        ])
    chunks.append("</svg>")

    path = Path(output_file)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    path.write_text("\n".join(chunks), encoding="utf-8")
    try:
        from IPython.display import SVG, display
        display(SVG(filename=str(path)))
    except ImportError:
        print(f"Color swatches saved to: {path}")
    return path


def _xml_escape(value: str) -> str:
    """Escape CSV text for safe inclusion in SVG XML."""
    return (value.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;").replace("'", "&apos;"))


if __name__ == "__main__":
    # A file dropped into a terminal is usually pasted as its full path,
    # sometimes surrounded by quotes. A command-line argument also supports
    # launching this script with an image file dropped onto it.
    image_path = sys.argv[1] if len(sys.argv) > 1 else input(
        "Drop an image file here or paste its path, then press Enter: "
    )
    if not image_path:
        raise SystemExit
    # POMDP output is a dictionary with `source`, `image_name`,
    # `runtime_seconds`, and `detected_pieces`. Each detected piece contains a
    # `recognition` dictionary with its bounding box, predicted color, and
    # ranked `part_candidates` / `color_candidates`; each candidate includes
    # a confidence score, Brickognize ID, and (for parts) a Rebrickable ID
    # when available. For example, get a part confidence with
    # `pomdp_output["detected_pieces"][0]["recognition"]["part_candidates"][0]["confidence"]`.
    # The full candidate data stays in this variable; terminal output below
    # shows only Brickognize's top part and color predictions.
    pomdp_output = find_parts_from_image(image_path)
    for result in pomdp_output["detected_pieces"]:
        recognition = result["recognition"]
        most_likely = recognition["part_candidates"][0]
        color = recognition["color_candidates"]
        color_name = color[0]["name"] if color else "color unknown"
        rebrickable_id = most_likely["rebrickable_part_num"] or "unmapped"
        print(f"{most_likely['name']} | Brickognize ID {most_likely['brickognize_id']} | "
              f"Rebrickable ID {rebrickable_id} | {color_name}")
    print(f"Runtime: {pomdp_output['runtime_seconds']:.3f}s")
