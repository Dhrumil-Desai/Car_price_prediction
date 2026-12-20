AutoValuate Pro - Admin Panel Upgrade

Run:
  pip install -r requirements.txt
  python -m streamlit run app.py

Demo accounts on first run:
  Admin: admin / admin123
  User:  user / user123

Admin navigation now includes:
1. Dashboard Overview
2. Manage Dataset Records (search/filter, create, edit, delete, CSV import/export)
3. Model Performance Metrics (hold-out evaluation of a Linear Regression baseline)
4. User Management (create accounts and activate/deactivate accounts)
5. Activity Logs
6. Model Training & Management (retrain and back up car_model.pkl)
7. Reports & Analytics (CSV and PDF summary exports)
8. System Status
9. Settings

Important:
- The first run creates admin_users.json. It stores SHA-256 password hashes for accounts created in the app.
- Change the demo admin password before deploying this application beyond a local academic demonstration. SHA-256 here is a basic local demo implementation, not a production password-storage scheme.
- Dataset edits/imports modify extended_car_details_1995_2026.csv directly. Keep backups before bulk changes.
- Model metrics are computed on a reproducible 80/20 hold-out split using a freshly fitted Linear Regression baseline. They are not historical metrics for the original pickle model.
- Retraining replaces car_model.pkl and creates car_model.pkl.backup first.
- Settings currently persist currency/table preferences; currency does not yet alter prediction calculations, which remain in INR.
- System status checks local application files and loaded objects. No separate FastAPI backend is assumed.
