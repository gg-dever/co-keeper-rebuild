import { useEffect, useState } from "react";
import { Model } from "./model/model";
import type { ModelFile } from "./model/types";

let pending: Promise<Model> | null = null;

function load(): Promise<Model> {
  pending ??= fetch(`${import.meta.env.BASE_URL}model.json`)
    .then((r) => {
      if (!r.ok) throw new Error(`model.json: ${r.status}`);
      return r.json() as Promise<ModelFile>;
    })
    .then((f) => new Model(f))
    .catch((e: unknown) => {
      pending = null;
      throw e;
    });
  return pending;
}

export type ModelState = { model: Model | null; failed: boolean };

/** The exported model, fetched once and shared by every section that runs it. */
export function useModel(): ModelState {
  const [state, setState] = useState<ModelState>({ model: null, failed: false });
  useEffect(() => {
    let live = true;
    load().then(
      (model) => live && setState({ model, failed: false }),
      () => live && setState({ model: null, failed: true }),
    );
    return () => {
      live = false;
    };
  }, []);
  return state;
}
