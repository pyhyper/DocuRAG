import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.main import app


class ModelFinderRoutesTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app, client=("127.0.0.1", 50000))

    @patch('app.llm.browser.open_in_explorer')
    def test_open_finder_endpoint(self, mock_open):
        mock_open.return_value = "/test/path"
        response = self.client.post("/settings/model/open-finder", json={"path": "/test/path"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["opened_path"], "/test/path")
        mock_open.assert_called_once_with("/test/path")

    @patch('app.llm.browser.pick_native_model')
    def test_pick_native_endpoint(self, mock_pick):
        mock_pick.return_value = "/test/path/model.safetensors"
        response = self.client.post("/settings/model/pick-native", json={"mode": "file"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["path"], "/test/path/model.safetensors")
        mock_pick.assert_called_once_with("file")


if __name__ == "__main__":
    unittest.main()
