/** One place for how numbers, field names and axes are written (#440). */

/** A number to `digits` places, except a whole number, which is written whole
 * ("5", not "5.0000"), and a value that rounds to zero, which never carries a
 * minus sign ("0.0000", not "-0.0000"). */
export function formatNumber(value: number, digits = 4): string {
  if (Number.isInteger(value)) return String(value);
  const fixed = value.toFixed(digits);
  return /^-0\.?0*$/.test(fixed) ? fixed.slice(1) : fixed;
}

/** A schema field name as a sentence-case label: "n_components" reads
 * "N components", "stratify_by" "Stratify by". */
export function sentenceLabel(name: string): string {
  const words = name.split("_").filter(Boolean).join(" ").toLowerCase();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

const AXIS_NAMES: Record<string, string> = {
  wavelength_nm: "Wavelength",
  "wavenumber_cm-1": "Wavenumber",
  "raman_shift_cm-1": "Raman shift",
  index: "Variable",
};

/** An axis title with its unit once: "Wavelength (nm)", not
 * "wavelength_nm (nm)". */
export function axisTitle(axis: { kind: string; unit?: string | null } | undefined): string {
  if (!axis) return "";
  const name = AXIS_NAMES[axis.kind] ?? sentenceLabel(axis.kind);
  return axis.unit ? `${name} (${axis.unit})` : name;
}
