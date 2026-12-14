type HeaderReader = Pick<Headers, "get">;

/** Resolve the client address from the proxy headers used by the deployment. */
export function clientIpFromHeaders(headers: HeaderReader): string {
  const forwarded = headers.get("x-forwarded-for");
  const firstForwarded = forwarded?.split(",", 1)[0]?.trim();
  if (firstForwarded) return firstForwarded;

  return headers.get("x-real-ip")?.trim() || "unknown";
}
