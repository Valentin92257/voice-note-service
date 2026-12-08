import json

import uvicorn

from common import CRM_KEY, CRM_VIEW, DATASET
from mock_crm.app import create_app

if __name__ == "__main__":
    fixtures = json.loads((DATASET / "fixtures.json").read_text())
    app = create_app(api_key=CRM_KEY, view_password=CRM_VIEW, fixtures=fixtures)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
