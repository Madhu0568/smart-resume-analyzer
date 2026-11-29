import unittest
from fastapi.testclient import TestClient
from app.main import app

class ApiTests(unittest.TestCase):
    def setUp(self): self.client=TestClient(app)
    def test_health(self):
        r=self.client.get("/health"); self.assertEqual(r.status_code,200); self.assertEqual(r.json()["status"],"ok")
    def test_profile_save_and_read(self):
        p={"candidate_id":"test-user","skills":["Python","SQL"],"preferred_locations":["Bengaluru"],"preferred_roles":["Backend Developer"],"experience_level":"Entry-level"}
        self.assertEqual(self.client.post("/profiles",json=p).status_code,200)
        r=self.client.get("/profiles/test-user"); self.assertEqual(r.status_code,200); self.assertEqual(r.json()["skills"],p["skills"])

if __name__=="__main__": unittest.main()
