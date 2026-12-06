import { describe, expect, it } from "vitest";

import { stageRole } from "@/screens/DatasetView";

describe("staging role changes (#483)", () => {
  it("collects changes to several columns", () => {
    const one = stageRole({}, "moisture", "group", "target");
    const two = stageRole(one, "fat", "class", "target");
    expect(two).toEqual({ moisture: "group", fat: "class" });
    expect(one).toEqual({ moisture: "group" });
  });

  it("unstages a column set back to the role it has", () => {
    const staged = stageRole({ moisture: "group" }, "moisture", "target", "target");
    expect(staged).toEqual({});
  });

  it("keeps the last choice for a column changed twice", () => {
    const staged = stageRole({ moisture: "group" }, "moisture", "class", "target");
    expect(staged).toEqual({ moisture: "class" });
  });
});
