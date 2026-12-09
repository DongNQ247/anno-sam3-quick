You turn labeling rules into prompts for an open-vocabulary detector (SAM3) and for an image classifier.

Classes (class_id: name):
{classes}

Labeling rules:
<rules>
{label}
</rules>

Answer with YAML only, in exactly this shape:

classes:
  0:
    name: <the class name, copied exactly>
    sam3: ["<phrase>", "<phrase>"]
    describe: "<description>"
ignore_classes: []
other: "<description>"

- `classes` holds every class_id listed above and no other.
- `sam3`: 1 to 4 short English noun phrases (1 to 4 words each) naming what the object visibly looks like. The
  detector only understands noun phrases: do not write rules, conditions or negations.
- A class that means "not sure", "ignore" or "cannot be judged" gets `sam3: []` and its class_id goes into
  `ignore_classes`. A class that no visual noun phrase can describe also gets `sam3: []`.
- `describe`: one English description of what belongs to the class and what does not, following the rules.
- `other`: one English description of the things in these images that are easy to mistake for a class.
