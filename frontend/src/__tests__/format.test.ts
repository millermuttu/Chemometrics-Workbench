import { describe, expect, it } from "vitest";

import { axisTitle, formatNumber, sentenceLabel } from "@/format";
import { spectralAxis, type PlotTheme } from "@/plot/theme";

describe("formatNumber (#440)", () => {
  it("writes a whole number whole", () => {
    expect(formatNumber(5)).toBe("5");
    expect(formatNumber(10)).toBe("10");
    expect(formatNumber(0)).toBe("0");
  });
  it("never writes a negative zero", () => {
    expect(formatNumber(-0.00001)).toBe("0.0000");
    expect(formatNumber(-0.00004, 3)).toBe("0.000");
    expect(formatNumber(-0)).toBe("0");
  });
  it("keeps a real negative and its places", () => {
    expect(formatNumber(-0.12345)).toBe("-0.1235");
    expect(formatNumber(2.5, 3)).toBe("2.500");
  });
});

describe("labels and axes (#440)", () => {
  it("writes field names in sentence case", () => {
    expect(sentenceLabel("n_components")).toBe("N components");
    expect(sentenceLabel("stratify_by")).toBe("Stratify by");
    expect(sentenceLabel("algorithm")).toBe("Algorithm");
  });
  it("names an axis once, with its unit", () => {
    expect(axisTitle({ kind: "wavelength_nm", unit: "nm" })).toBe("Wavelength (nm)");
    expect(axisTitle({ kind: "wavenumber_cm-1", unit: "cm-1" })).toBe("Wavenumber (cm-1)");
    expect(axisTitle({ kind: "index", unit: null })).toBe("Variable");
  });
});

describe("spectralAxis (#468)", () => {
  const theme = {} as PlotTheme;
  it("draws a wavenumber axis high to low", () => {
    expect(spectralAxis(theme, { kind: "wavenumber_cm-1", unit: "cm-1" }).autorange).toBe("reversed");
  });
  it("keeps wavelength, Raman shift and index low to high", () => {
    for (const kind of ["wavelength_nm", "raman_shift_cm-1", "index"]) {
      expect(spectralAxis(theme, { kind })).not.toHaveProperty("autorange");
    }
    expect(spectralAxis(theme, undefined)).not.toHaveProperty("autorange");
  });
});
