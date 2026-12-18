import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The API is src/api/app.py:  uvicorn src.api.app:app --port 8000
export default defineConfig({ plugins: [react(), tailwindcss()], server: { proxy: { "/api": "http://localhost:8000" } } });
