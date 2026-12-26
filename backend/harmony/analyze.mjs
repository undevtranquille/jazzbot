// tonal, as is: reads {chords, key} as JSON on stdin, writes what tonal returns on
// stdout. Called by jazzbot.harmony.engine, one process per analysis.
import { readFileSync } from "node:fs";
import { Chord, Key, Progression } from "tonal";
// Resolved like the import above: the version of the tonal that runs.
import tonalPackage from "tonal/package.json" with { type: "json" };

const { chords, key } = JSON.parse(readFileSync(0, "utf8")); // 0: stdin
const values = chords.map((c) => c.value);
const keyAreas = Progression.keyAreas(chords);

// Never one reading: each chord in the given key, if any, and in every area holding it.
const readings = values.map((value, i) => {
  const areas = keyAreas.filter((a) => a.start <= i && i < a.end).map((a) => a.key);
  const around = { previous: values[i - 1], next: values[i + 1] };
  const contexts = [...new Set([key, ...areas].filter(Boolean))];
  return Object.fromEntries(contexts.map((k) => [k, Key.analyzeChord(k, value, around)]));
});

process.stdout.write(
  JSON.stringify({
    tonal: tonalPackage.version,
    chords: values.map((v) => Chord.get(v)),
    keys: Progression.keys(chords),
    keyAreas,
    // find gives name, start, length and tonic: never a pattern's aliases, some of
    // which are the titles of real tunes.
    patterns: Progression.patterns().flatMap((p) => Progression.find(values, p.name)),
    readings,
  }),
);
