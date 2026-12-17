"""Tests for taosmd.gpu_lease: the GPU lease gate."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from taosmd.gpu_lease import GpuLeaseClient, resolve_device


class TestGpuLeaseClient:
    """Tests for GpuLeaseClient class."""

    def test_check_returns_false_on_connection_error(self):
        """check() returns False on connection error."""
        import urllib.error
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("down")):
            client = GpuLeaseClient("http://localhost:8000/lease")
            assert client.check() is False

    def test_check_returns_true_on_ok_response(self):
        """check() returns True when lease service returns ok."""
        import json
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_resp = MagicMock()
            mock_resp.status = 200
            mock_resp.read.return_value = json.dumps({"ok": True}).encode()
            mock_urlopen.return_value.__enter__.return_value = mock_resp
            client = GpuLeaseClient("http://localhost:8000/lease")
            assert client.check() is True

    def test_claim_returns_true(self):
        """claim() returns True when lease service accepts."""
        import json
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_resp = MagicMock()
            mock_resp.status = 200
            mock_resp.read.return_value = json.dumps({"ok": True}).encode()
            mock_urlopen.return_value.__enter__.return_value = mock_resp
            client = GpuLeaseClient("http://localhost:8000/lease")
            assert client.claim() is True

    def test_check_and_claim_true_on_ok_200(self):
        """200 with {"ok": true} grants the lease through check() and claim()."""
        import json
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_resp = MagicMock()
            mock_resp.status = 200
            mock_resp.read.return_value = json.dumps({"ok": True}).encode()
            mock_urlopen.return_value.__enter__.return_value = mock_resp
            client = GpuLeaseClient("http://localhost:8000/lease")
            assert client.check() is True
            assert client.claim() is True

    def test_renew_returns_true(self):
        """renew() returns True when lease service accepts."""
        import json
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_resp = MagicMock()
            mock_resp.status = 200
            mock_resp.read.return_value = json.dumps({"ok": True}).encode()
            mock_urlopen.return_value.__enter__.return_value = mock_resp
            client = GpuLeaseClient("http://localhost:8000/lease")
            assert client.renew() is True

    def test_release_returns_true(self):
        """release() returns True when lease service accepts."""
        import json
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_resp = MagicMock()
            mock_resp.status = 200
            mock_resp.read.return_value = json.dumps({"ok": True}).encode()
            mock_urlopen.return_value.__enter__.return_value = mock_resp
            client = GpuLeaseClient("http://localhost:8000/lease")
            assert client.release() is True

    def _resp(self, body: bytes, status: int = 200):
        mock_resp = MagicMock()
        mock_resp.status = status
        mock_resp.read.return_value = body
        return mock_resp

    def test_check_false_on_empty_200_body(self):
        """A 200 with an empty body means no lease (fail closed)."""
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.return_value.__enter__.return_value = self._resp(b"")
            client = GpuLeaseClient("http://localhost:8000/lease")
            assert client.check() is False

    def test_check_false_on_non_json_200_body(self):
        """A 200 with a non-JSON body means no lease (fail closed)."""
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.return_value.__enter__.return_value = self._resp(b"not json")
            client = GpuLeaseClient("http://localhost:8000/lease")
            assert client.check() is False

    def test_check_false_on_non_object_200_body(self):
        """A 200 with a non-object JSON body means no lease (fail closed)."""
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.return_value.__enter__.return_value = self._resp(b"[1, 2, 3]")
            client = GpuLeaseClient("http://localhost:8000/lease")
            assert client.check() is False

    def test_check_false_on_missing_ok(self):
        """A 200 with no ok field means no lease (fail closed)."""
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.return_value.__enter__.return_value = self._resp(b'{"foo": 1}')
            client = GpuLeaseClient("http://localhost:8000/lease")
            assert client.check() is False

    def test_check_false_on_non_true_ok_string(self):
        """A 200 with ok as a truthy non-boolean string means no lease (fail closed)."""
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.return_value.__enter__.return_value = self._resp(
                b'{"ok": "true"}'
            )
            client = GpuLeaseClient("http://localhost:8000/lease")
            assert client.check() is False

    def test_check_false_on_non_true_ok_int(self):
        """A 200 with ok as a truthy non-boolean number means no lease (fail closed)."""
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.return_value.__enter__.return_value = self._resp(b'{"ok": 1}')
            client = GpuLeaseClient("http://localhost:8000/lease")
            assert client.check() is False


class TestResolveDevice:
    """Tests for resolve_device function."""

    def test_no_lease_returns_preferred(self):
        """Without require_lease, preferred_device is returned unchanged."""
        assert resolve_device("cuda:0", False, None) == "cuda:0"
        assert resolve_device("auto", False, None) == "auto"
        assert resolve_device("cpu", False, None) == "cpu"

    def test_require_lease_auto_no_lease(self):
        """With require_lease and auto, no lease held -> cpu."""
        # No lease client = no lease held
        result = resolve_device("auto", True, None)
        assert result == "cpu"

    def test_require_lease_auto_with_lease(self):
        """With require_lease and auto, lease held -> auto."""
        fake_client = MagicMock()
        fake_client.check.return_value = True
        result = resolve_device("auto", True, fake_client)
        assert result == "auto"

    def test_require_lease_cuda_with_lease(self):
        """With require_lease and cuda, lease held -> cuda."""
        fake_client = MagicMock()
        fake_client.check.return_value = True
        result = resolve_device("cuda:0", True, fake_client)
        assert result == "cuda:0"

    def test_require_lease_cuda_no_lease(self):
        """With require_lease and cuda, no lease -> cpu."""
        fake_client = MagicMock()
        fake_client.check.return_value = False
        result = resolve_device("cuda:0", True, fake_client)
        assert result == "cpu"

    def test_require_lease_cpu_unchanged(self):
        """With require_lease and cpu, unchanged."""
        assert resolve_device("cpu", True, None) == "cpu"

    def test_require_lease_auto_no_check_method(self):
        """With require_lease and auto, fake client without check method -> cpu."""
        class NoCheck:
            pass
        fake_client = NoCheck()
        result = resolve_device("auto", True, fake_client)
        assert result == "cpu"

    def test_require_lease_cuda_no_check_method_fail_closed(self):
        """With require_lease and cuda, fake client without check -> cpu (fail closed)."""
        class NoCheck:
            pass
        fake_client = NoCheck()
        result = resolve_device("cuda:0", True, fake_client)
        assert result == "cpu"
