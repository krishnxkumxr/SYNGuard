"""
run_dashboard_server.py

Launches a local web server to host the interactive Satellite Sync & Positioning Dashboard.
Open http://localhost:8000 in your web browser.
"""

import http.server
import socketserver
import webbrowser
from pathlib import Path

PORT = 8000
BASE_DIR = Path(__file__).resolve().parent


class DashboardHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BASE_DIR), **kwargs)

    def do_GET(self):
        # Redirect /favicon.ico → /favicon.svg  (eliminates 404 in browser tab)
        if self.path == "/favicon.ico":
            self.send_response(301)
            self.send_header("Location", "/favicon.svg")
            self.end_headers()
            return
        # Redirect root / → /login.html
        if self.path == "/":
            self.send_response(301)
            self.send_header("Location", "/login.html")
            self.end_headers()
            return
        super().do_GET()

    def log_message(self, format, *args):
        # Only show non-favicon requests to keep terminal clean


        if "favicon" not in args[0]:
            super().log_message(format, *args)


def main():
    print("=" * 60)
    print("SATELLITE SYNC & POSITIONING LIVE SERVER WITH LOGIN")
    print("=" * 60)
    print(f"Serving website from: {BASE_DIR}")
    print(f"Login URL : http://localhost:{PORT}/login.html")
    print(f"Dashboard : http://localhost:{PORT}/dashboard.html")
    print(f"Press Ctrl+C to stop the server.\n")

    webbrowser.open(f"http://localhost:{PORT}/login.html")

    with socketserver.TCPServer(("", PORT), DashboardHandler) as httpd:
        httpd.allow_reuse_address = True
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nDashboard server stopped.")


if __name__ == "__main__":
    main()
