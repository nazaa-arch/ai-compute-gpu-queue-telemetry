import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AI Compute & GPU Queue Telemetry | Prometheus & Loki Ready",
  description:
    "Monitor GPU compute utilization, VRAM saturation, RAG job queues, and LLM token spend.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
