import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Fitfolio · AI Digital Wardrobe",
  description: "AI-powered digital wardrobe, outfit studio, and lookbook.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" data-theme="dark">
      <body className="antialiased">{children}</body>
    </html>
  );
}
