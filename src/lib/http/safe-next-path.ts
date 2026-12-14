const FALLBACK_PATH = "/capture";
const LOCAL_ORIGIN = "http://localhost";
const UNSAFE_CHARACTERS = /[\\\u0000-\u001f\u007f]/;

/** Accept only same-origin absolute paths for post-auth navigation. */
export function safeNextPath(nextPath?: string): string {
  if (
    !nextPath ||
    !nextPath.startsWith("/") ||
    UNSAFE_CHARACTERS.test(nextPath)
  ) {
    return FALLBACK_PATH;
  }

  try {
    const resolved = new URL(nextPath, LOCAL_ORIGIN);
    if (resolved.origin !== LOCAL_ORIGIN) return FALLBACK_PATH;
    return `${resolved.pathname}${resolved.search}${resolved.hash}`;
  } catch {
    return FALLBACK_PATH;
  }
}
