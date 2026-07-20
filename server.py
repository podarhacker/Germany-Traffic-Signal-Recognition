import http.server, os, socketserver

os.chdir(os.path.join(os.path.dirname(__file__), "web"))
port = int(os.environ.get("PORT", "8000"))

with socketserver.TCPServer(("0.0.0.0", port), http.server.SimpleHTTPRequestHandler) as httpd:
    print(f"serving web/ on :{port}")
    httpd.serve_forever()
