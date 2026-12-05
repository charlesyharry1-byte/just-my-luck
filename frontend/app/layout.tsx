import type { Metadata, Viewport } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import { PwaRegistrar } from "@/components/PwaRegistrar";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const viewport: Viewport = {
  themeColor: "#090D16",
};

export const metadata: Metadata = {
  title: "Just My Luck | NBA & Soccer Stat Projections",
  description:
    "Statistical estimates for NBA and soccer performance. Not financial or betting advice.",
  appleWebApp: {
    capable: true,
    statusBarStyle: "black-translucent",
    title: "Just My Luck",
  },
  icons: {
    apple: "/apple-touch-icon.png",
  },
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased dark`}
    >
      <body className="flex min-h-full flex-col bg-[#070b12] font-sans text-zinc-100">
        <PwaRegistrar />
        {children}
      </body>
    </html>
  );
}
