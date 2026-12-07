// Copy the nightly batch output into public/ so the app (and the built page) can load it.
import { copyFileSync, existsSync } from "node:fs";
for (const f of ["pulse.json", "dts_model.json"]) {
  const src = new URL(`../../artifacts/${f}`, import.meta.url);
  if (!existsSync(src)) { console.error(`missing artifacts/${f}: run python pipeline/run_all.py first`); process.exit(1); }
  copyFileSync(src, new URL(`../public/${f}`, import.meta.url));
}
console.log("copied pulse.json + dts_model.json → web/public");
