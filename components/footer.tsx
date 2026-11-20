export function Footer() {
  return (
    <footer className="pb-10 text-center">
      <p
        data-meadow-cover
        className="inline-block rounded-full bg-paper/85 px-4 py-1.5 font-mono text-[11px] text-muted shadow-[0_6px_20px_rgba(5,15,5,0.3)]"
      >
        &copy; {new Date().getFullYear()} Kianna Ng &middot; somewhere in this meadow, a cat is napping
      </p>
    </footer>
  );
}
