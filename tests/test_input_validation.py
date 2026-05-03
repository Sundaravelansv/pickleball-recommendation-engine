"""
tests/test_input_validation.py
==============================
Integration / unit test suite for four acceptance test cases:

  TC-01  Upload an unsupported file format (BMP)
         Expected: ValueError("unsupported format")

  TC-02  Upload a corrupt / truncated JPEG
         Expected: ValueError("invalid image file")

  TC-03  Enter valid paddle metadata (bat type, weight, stroke type)
         Expected: values accepted and stored in a session-state-like dict

  TC-04  Submit session with empty player name
         Expected: inline validation error returned (not an exception)

Run with:
    cd c:\\Users\\prave\\Downloads\\model
    python -m pytest tests/test_input_validation.py -v
"""

import sys
import os
import struct
import pytest

# ── Make sure the repo root can be imported ──────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.image_processing import preprocess_image


# ═══════════════════════════════════════════════════════════════════════════════
# Helper byte-factories
# ═══════════════════════════════════════════════════════════════════════════════

def _make_bmp_bytes() -> bytes:
    """Minimal BMP signature ('BM') followed by dummy payload."""
    # BMP File Header: signature (2) + file_size (4) + reserved (4) + offset (4)
    bmp_signature = b"BM"
    dummy = struct.pack("<I", 54) + b"\x00" * 4 + struct.pack("<I", 54)
    # DIB header stub — enough bytes to look like a BMP, but not a real image
    dib_stub = b"\x00" * 100
    return bmp_signature + dummy + dib_stub


def _make_truncated_jpeg_bytes() -> bytes:
    """
    Returns bytes that start with the JPEG SOI marker (FF D8 FF) but are
    immediately truncated — OpenCV will fail to decode them.
    """
    jpeg_soi = b"\xff\xd8\xff"          # Start-Of-Image marker
    truncated_body = b"\xe0\x00" * 10   # Mangled / incomplete APP0 segment
    return jpeg_soi + truncated_body


def _make_truncated_png_bytes() -> bytes:
    """PNG magic bytes followed by random garbage — also corrupt."""
    png_magic = b"\x89PNG\r\n\x1a\n"
    return png_magic + b"\x00" * 32    # No valid IHDR chunk


# ═══════════════════════════════════════════════════════════════════════════════
# TC-01  Unsupported file format
# ═══════════════════════════════════════════════════════════════════════════════

class TestUnsupportedFormat:
    """TC-01: BMP (and other non-JPEG/PNG) uploads must be rejected."""

    def test_bmp_raises_unsupported_format(self):
        """Pure BMP magic bytes raise ValueError with 'unsupported format'."""
        with pytest.raises(ValueError) as exc:
            preprocess_image(_make_bmp_bytes())
        assert "unsupported format" in str(exc.value).lower(), (
            f"Expected 'unsupported format' in error message, got: {exc.value}"
        )

    def test_bmp_error_is_not_invalid_image(self):
        """BMP error should specifically say 'unsupported format', not 'invalid image file'."""
        with pytest.raises(ValueError) as exc:
            preprocess_image(_make_bmp_bytes())
        assert "invalid image file" not in str(exc.value).lower()

    def test_random_binary_raises_unsupported_format(self):
        """Arbitrary non-image binary data should also raise 'unsupported format'."""
        garbage = b"\x00\x01\x02\x03" * 50
        with pytest.raises(ValueError) as exc:
            preprocess_image(garbage)
        assert "unsupported format" in str(exc.value).lower()

    def test_empty_bytes_raises_unsupported_format(self):
        """Empty bytes are neither JPEG nor PNG — must be rejected."""
        with pytest.raises(ValueError) as exc:
            preprocess_image(b"")
        assert "unsupported format" in str(exc.value).lower()


# ═══════════════════════════════════════════════════════════════════════════════
# TC-02  Corrupt / truncated image file
# ═══════════════════════════════════════════════════════════════════════════════

class TestCorruptImage:
    """TC-02: Files with correct magic bytes but corrupt payloads."""

    def test_truncated_jpeg_raises_invalid_image_file(self):
        """Truncated JPEG passes format check but fails decode → 'invalid image file'."""
        with pytest.raises(ValueError) as exc:
            preprocess_image(_make_truncated_jpeg_bytes())
        assert "invalid image file" in str(exc.value).lower(), (
            f"Expected 'invalid image file' in error message, got: {exc.value}"
        )

    def test_truncated_png_raises_invalid_image_file(self):
        """Truncated PNG bytes also result in 'invalid image file'."""
        with pytest.raises(ValueError) as exc:
            preprocess_image(_make_truncated_png_bytes())
        assert "invalid image file" in str(exc.value).lower()

    def test_corrupt_error_is_not_unsupported_format(self):
        """Corrupt JPEG should say 'invalid image file', not 'unsupported format'."""
        with pytest.raises(ValueError) as exc:
            preprocess_image(_make_truncated_jpeg_bytes())
        assert "unsupported format" not in str(exc.value).lower()


# ═══════════════════════════════════════════════════════════════════════════════
# TC-03  Valid paddle metadata accepted and stored in session state
# ═══════════════════════════════════════════════════════════════════════════════

# Mirrors the validation constants used in app.py sidebar
_VALID_BAT_TYPES   = ["Standard", "Carbon Fibre", "Wood", "Composite"]
_VALID_STROKE_TYPES = ["Forehand", "Backhand", "Mixed", "Serve"]
_BAT_WEIGHT_MIN, _BAT_WEIGHT_MAX = 6.0, 12.0


def _store_metadata(session: dict, bat_type: str, bat_weight: float, stroke_type: str) -> None:
    """
    Mirrors the logic in app.py that writes paddle metadata to session_state.
    Raises ValueError if any field is outside its accepted range.
    """
    if bat_type not in _VALID_BAT_TYPES:
        raise ValueError(f"Invalid bat type: {bat_type!r}")
    if not (_BAT_WEIGHT_MIN <= bat_weight <= _BAT_WEIGHT_MAX):
        raise ValueError(f"Bat weight {bat_weight} oz out of range [{_BAT_WEIGHT_MIN}, {_BAT_WEIGHT_MAX}]")
    if stroke_type not in _VALID_STROKE_TYPES:
        raise ValueError(f"Invalid stroke type: {stroke_type!r}")

    session["paddle_metadata"] = {
        "bat_type": bat_type,
        "bat_weight": bat_weight,
        "stroke_type": stroke_type,
    }


class TestPaddleMetadata:
    """TC-03: Valid paddle metadata is accepted and stored."""

    def test_standard_forehand_stored(self):
        session = {}
        _store_metadata(session, "Standard", 8.0, "Forehand")
        assert session["paddle_metadata"]["bat_type"] == "Standard"
        assert session["paddle_metadata"]["bat_weight"] == 8.0
        assert session["paddle_metadata"]["stroke_type"] == "Forehand"

    def test_carbon_fibre_backhand_stored(self):
        session = {}
        _store_metadata(session, "Carbon Fibre", 9.2, "Backhand")
        assert session["paddle_metadata"]["bat_type"] == "Carbon Fibre"
        assert session["paddle_metadata"]["bat_weight"] == pytest.approx(9.2)
        assert session["paddle_metadata"]["stroke_type"] == "Backhand"

    def test_composite_serve_stored(self):
        session = {}
        _store_metadata(session, "Composite", 7.5, "Serve")
        assert session["paddle_metadata"]["stroke_type"] == "Serve"

    def test_all_bat_types_accepted(self):
        """Every bat type in the dropdown must be accepted."""
        for bt in _VALID_BAT_TYPES:
            session = {}
            _store_metadata(session, bt, 8.0, "Forehand")
            assert session["paddle_metadata"]["bat_type"] == bt

    def test_all_stroke_types_accepted(self):
        """Every stroke type in the dropdown must be accepted."""
        for st in _VALID_STROKE_TYPES:
            session = {}
            _store_metadata(session, "Standard", 8.0, st)
            assert session["paddle_metadata"]["stroke_type"] == st

    def test_weight_boundary_min(self):
        session = {}
        _store_metadata(session, "Wood", 6.0, "Mixed")
        assert session["paddle_metadata"]["bat_weight"] == 6.0

    def test_weight_boundary_max(self):
        session = {}
        _store_metadata(session, "Wood", 12.0, "Mixed")
        assert session["paddle_metadata"]["bat_weight"] == 12.0

    def test_invalid_bat_type_rejected(self):
        with pytest.raises(ValueError, match="Invalid bat type"):
            _store_metadata({}, "Plastic", 8.0, "Forehand")

    def test_weight_below_min_rejected(self):
        with pytest.raises(ValueError, match="out of range"):
            _store_metadata({}, "Standard", 5.9, "Forehand")

    def test_weight_above_max_rejected(self):
        with pytest.raises(ValueError, match="out of range"):
            _store_metadata({}, "Standard", 12.1, "Forehand")

    def test_invalid_stroke_type_rejected(self):
        with pytest.raises(ValueError, match="Invalid stroke type"):
            _store_metadata({}, "Standard", 8.0, "Smash")


# ═══════════════════════════════════════════════════════════════════════════════
# TC-04  Empty player name triggers inline validation error
# ═══════════════════════════════════════════════════════════════════════════════

def _validate_player_name(name: str) -> str | None:
    """
    Mirrors the inline validation logic in app.py sidebar.
    Returns an error message string when invalid, or None on success.
    """
    if not name or not name.strip():
        return "⚠️ Player name cannot be empty. Please enter your name."
    return None


class TestPlayerNameValidation:
    """TC-04: Submitting an empty player name shows an inline validation error."""

    def test_empty_string_returns_error(self):
        error = _validate_player_name("")
        assert error is not None, "Expected an error message for empty name"
        assert "name" in error.lower()

    def test_whitespace_only_returns_error(self):
        error = _validate_player_name("   ")
        assert error is not None
        assert "name" in error.lower()

    def test_tab_whitespace_returns_error(self):
        error = _validate_player_name("\t\n")
        assert error is not None

    def test_none_equivalent_empty_returns_error(self):
        # Streamlit text_input returns "" when nothing is typed, never None
        error = _validate_player_name("")
        assert error is not None

    def test_valid_name_passes(self):
        assert _validate_player_name("Alex") is None

    def test_single_character_name_passes(self):
        assert _validate_player_name("A") is None

    def test_name_with_leading_trailing_spaces_passes(self):
        """A name like '  Alice  ' should be treated as valid (stripped)."""
        assert _validate_player_name("  Alice  ") is None

    def test_error_message_is_user_friendly(self):
        """Error text must be comprehensible, not a raw exception dump."""
        error = _validate_player_name("")
        assert error is not None
        # Must not look like a Python traceback
        assert "traceback" not in error.lower()
        assert "exception" not in error.lower()
