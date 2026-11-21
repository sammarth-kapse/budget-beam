import { STYLE } from "@/lib/data";
import { METHODS, type LiveAnswer, type Method } from "@/lib/types";

export function LiveMethodOptions({answer, exclude}: {answer: LiveAnswer; exclude?: Method}) {
  const methods = METHODS.filter(m => answer.results[m] && m !== exclude);
  const option = (m: Method) => <option key={m} value={m}>{STYLE[m].label}
    {m === "oracle" ? " · bound" : answer.methods[m]?.in_range === false ? " · out of range" : ""}
  </option>;
  return <>
    <optgroup label="Methods">{methods.filter(m => !STYLE[m].tuned).map(option)}</optgroup>
    <optgroup label="Tuned one-shot variants">{methods.filter(m => STYLE[m].tuned).map(option)}</optgroup>
  </>;
}
