#!/bin/bash
echo "🚀 Starting Document Similarity Framework..."

echo "📦 1/2: Starting FastAPI Backend on Port 8001..."
# Run the backend in the background and capture its process ID
venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8001 &
BACKEND_PID=$!

echo "🎨 2/2: Starting Frontend UI on Port 8000..."
# Run the frontend in the background and capture its process ID
python3 -m http.server 8000 &
FRONTEND_PID=$!

echo ""
echo "✅ Both servers are now running!"
echo "➡️  Open your browser to: http://localhost:8000"
echo ""
echo "Press Ctrl+C at any time to stop both servers safely."

# Trap the Ctrl+C (SIGINT) signal to cleanly kill both background processes
trap "echo '🛑 Stopping servers...'; kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit" SIGINT SIGTERM

# Wait indefinitely so the script doesn't exit immediately
wait
