/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  output: "standalone",
  images: {
    remotePatterns: [
      // Image CDN (used in <Image src={url} />)
      { protocol: "https", hostname: "images.unsplash.com", pathname: "/**" },
      { protocol: "https", hostname: "plus.unsplash.com", pathname: "/**" },
      { protocol: "https", hostname: "upload.wikimedia.org", pathname: "/**" },
      { protocol: "https", hostname: "commons.wikimedia.org", pathname: "/**" },
      // API host is not used for <Image>, but listed so tooling / future proxies stay consistent
      { protocol: "https", hostname: "api.unsplash.com", pathname: "/**" },
    ],
  },
  /**
   * Proxy API calls through Next.js so the browser uses same-origin URLs (/travel-api/*).
   * Avoids CORS and "Failed to fetch" when mixing localhost vs 127.0.0.1.
   * Set BACKEND_URL (e.g. in frontend/.env.local) to your FastAPI base; default is local :8000.
   */
  async rewrites() {
    const backend = (process.env.BACKEND_URL || "http://127.0.0.1:8000").replace(
      /\/$/,
      ""
    );
    return [
      {
        source: "/travel-api/:path*",
        destination: `${backend}/:path*`,
      },
    ];
  },
};

export default nextConfig;
