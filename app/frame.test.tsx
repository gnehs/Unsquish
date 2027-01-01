// A frame under the toolbar or the dock hides what the comparison is for.
import { test, expect } from "nsh/test";
import { fit, middle } from "./frame";

test("an unzoomed frame keeps its shape and stays clear of the toolbar and the dock", () => {
  for (const size of [{ width: 1020, height: 840 }, { width: 680, height: 620 }, { width: 340, height: 620 }])
    for (const aspect of [16 / 9, 9 / 16, 1, 3]) {
      const box = fit(size, aspect);
      expect(Math.abs(box.width / box.height - aspect)).toBeLessThan(1e-9);
      expect(box.top).toBeGreaterThanOrEqual(52);
      expect(size.height - box.top - box.height).toBeGreaterThanOrEqual(76);
      expect(box.left).toBeGreaterThanOrEqual(0);
      expect(Math.abs(box.top + box.height / 2 - middle(size.height))).toBeLessThan(1e-9);
    }
});
