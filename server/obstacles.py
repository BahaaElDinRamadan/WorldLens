"""Image-space observations and per-device short-lived obstacle tracking. No ranging."""

HAZARD_PRIORITY = {
    'stairs': 5, 'steps': 5, 'curb': 5, 'barrier': 5, 'wall': 5,
    'person': 4, 'car': 4, 'truck': 4, 'bus': 4, 'motorcycle': 4,
    'bicycle': 4, 'door': 4, 'railing': 4, 'ramp': 4, 'stroller': 4,
    'chair': 2, 'couch': 2, 'dining table': 2, 'bed': 2, 'bench': 2,
    'suitcase': 2, 'backpack': 2, 'box': 2, 'luggage': 2,
    'traffic cone': 3,
}

# A warning is "urgent" (may interrupt the user's answer) only when something that can
# hurt the user is large and central, or any hazard is closing in fast. Furniture and
# doors that are merely visible are "info": spoken only when nothing else is going on.
URGENT_LABELS = {'stairs', 'steps', 'curb', 'barrier', 'person', 'car', 'truck', 'bus',
                 'motorcycle', 'bicycle', 'stroller', 'traffic cone'}
URGENT_AREA = .10
APPROACH_AREA = .15
# "Approaching" compares the object's size with how it looked about this long ago, so the check
# behaves the same whether frames are analysed once a second (CPU) or several times a second (GPU).
APPROACH_WINDOW_SECONDS = 1.2
INFO_COOLDOWN_SECONDS = 30  # The same stationary chair/door/table is not repeated.
# Spoken alerts need stronger evidence than answers. Live, YOLO-World said "Scissors ahead" with no
# scissors in view: everyday objects outside HAZARD_PRIORITY are rarely obstacles, so they must be
# seen confidently in several frames. Doors keep their low detector threshold (.10): YOLO-World
# scores real doors around .15 (datasets/scene-samples/door-open.jpg). Confidence is averaged over
# the last frames of the track.
ALERT_MIN_CONFIDENCE = .25
DOOR_LABELS = {'door', 'doorway'}
OTHER_MIN_CONFIDENCE = .50
OTHER_MIN_HITS = 3


def alert_worthy(track):
    confidences = track.get('confidences') or [1.0]
    mean = sum(confidences)/len(confidences)
    if track['object']['label'] in HAZARD_PRIORITY or track['object']['label'] in DOOR_LABELS:
        return track['hits'] >= 2 and (mean >= ALERT_MIN_CONFIDENCE or track['object']['label'] in DOOR_LABELS)
    return track['hits'] >= OTHER_MIN_HITS and mean >= OTHER_MIN_CONFIDENCE


def describe(objects):
    if not objects:
        return "No obstacle is currently detected in the camera view; the view may still be incomplete and path safety is unconfirmed."
    items = sorted(objects, key=lambda o: (o.get('position') == 'center', o.get('area_ratio', 0)), reverse=True)
    return "Detected in the camera view: " + "; ".join(dict.fromkeys(o['label'] + " " + o.get('position', 'position unknown') + (", occupies a large part of the view" if o.get('area_ratio', 0) > .25 else "") for o in items[:5])) + ". Distances and path safety are unconfirmed."


def object_summary(objects):
    positions = {'left': 'on the left', 'center': 'in the center', 'right': 'on the right'}
    items = sorted(objects, key=lambda o: o.get('area_ratio', 0), reverse=True)
    descriptions = []
    for obj in items:
        label = obj['label']
        where = positions.get(obj.get('position'), '')
        article = '' if label in ('skis', 'scissors', 'broccoli') else ('an ' if label[:1].lower() in 'aeiou' else 'a ')
        phrase = (article + label + ' ' + where).strip()
        if phrase not in descriptions:
            descriptions.append(phrase)
        if len(descriptions) == 2:
            break
    if not descriptions:
        return ''
    summary = ' and '.join(descriptions) if len(descriptions) < 3 else ', '.join(descriptions[:-1]) + ', and ' + descriptions[-1]
    return summary[0].upper() + summary[1:] + '.'


def spatialize(objects, size):
    width, height = size
    for o in objects:
        x1, y1, x2, y2 = o['box']
        center = (x1+x2)/2/width
        o['position'] = 'left' if center < 1/3 else 'right' if center > 2/3 else 'center'
        o['area_ratio'] = round(max(0, x2-x1)*max(0, y2-y1)/(width*height), 4)
    return objects


def iou(a, b):
    x = max(0, min(a[2], b[2])-max(a[0], b[0]))
    y = max(0, min(a[3], b[3])-max(a[1], b[1]))
    intersection = x*y
    return intersection/max(1, (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)


class ObstacleTracker:
    def __init__(self):
        self.tracks = []
        self.sequence = 0
        self.event = None
        self.last_alert = -100
        self.find_chair_until = 0
        self.info_spoken = {}

    def visible_info(self, now):
        """Best ordinary (non-urgent) object that is in view *right now*, for the after-answer cue.

        Built only from tracks seen within the last 1.5 s, so it is never a replay of a stale event.
        """
        live = [t for t in self.tracks if now-t['seen'] < 1.5 and alert_worthy(t) and not t.get('urgent')
                and t['object']['label'] in HAZARD_PRIORITY]
        if not live:
            return None
        t = max(live, key=lambda t: (HAZARD_PRIORITY.get(t['object']['label'], 1), t['object']['position'] == 'center', t['object']['area_ratio']))
        obj = t['object']
        position = 'ahead' if obj['position'] == 'center' else obj['position']
        return dict(ts=t['seen'], text=f"{obj['label'].capitalize()} {position}.", kind='visible', urgent=False, label=obj['label'])

    def update(self, objects, now):
        self.tracks = [t for t in self.tracks if now-t['seen'] < 4]
        used = set()
        candidates = []
        for o in objects:
            matches = [t for t in self.tracks if id(t) not in used and t['object']['label'] == o['label'] and iou(t['object']['box'], o['box']) > .25]
            t = max(matches, key=lambda t: iou(t['object']['box'], o['box'])) if matches else None
            if t is None:
                t = dict(object=o, seen=now, hits=0, spoken=-100, spoken_area=0, position=o['position'], history=[])
                self.tracks.append(t)
            used.add(id(t))
            moved = t['position'] != o['position']
            area = o.get('area_ratio', 0)
            history = [(ts, a) for ts, a in t.get('history', []) if now-ts <= APPROACH_WINDOW_SECONDS]
            reference = history[0][1] if history else t['object'].get('area_ratio', 0)
            expanding = area >= .06 and area >= 1.25 * reference
            confidences = (t.get('confidences', []) + [o.get('confidence', 1.0)])[-3:]
            t.update(object=o, seen=now, hits=t['hits']+1, history=history+[(now, area)], confidences=confidences)
            finding = now < self.find_chair_until and o['label'] == 'chair'
            center = o.get('position') == 'center'
            relevant = o['label'] in HAZARD_PRIORITY
            central = center and (area >= .10 or expanding)
            side_hazard = relevant and not center and area >= .08
            changed = moved or area >= 1.5 * t['spoken_area']
            # Only real obstacles can become urgent by approaching (a banana held up is not a hazard).
            t['urgent'] = bool(center and ((o['label'] in URGENT_LABELS and area >= URGENT_AREA)
                                           or (relevant and expanding and area >= APPROACH_AREA)))
            # Ordinary objects are announced once, then stay quiet for INFO_COOLDOWN_SECONDS.
            quiet = not t['urgent'] and not finding and now-self.info_spoken.get((o['label'], o['position']), -1e9) < INFO_COOLDOWN_SECONDS
            # An object first announced as ordinary that turns urgent (e.g. approaching fast) is
            # escalated at once rather than waiting out the usual repeat gaps.
            escalation = t['urgent'] and t['spoken'] >= 0 and not t.get('spoken_urgent')
            if (finding or central or side_hazard) and alert_worthy(t) and not quiet and (
                    t['spoken'] < 0 or changed and now-t['spoken'] >= 5 or escalation):
                candidates.append(t)
        if candidates and (now-self.last_alert >= 4 or any(
                c['urgent'] and c['spoken'] >= 0 and not c.get('spoken_urgent') for c in candidates)):
            t = max(candidates, key=lambda t: (
                t.get('urgent', False),
                HAZARD_PRIORITY.get(t['object']['label'], 1),
                t['object']['position'] == 'center',
                now < self.find_chair_until and t['object']['label'] == 'chair',
                t['object']['area_ratio'],
            ))
            t.update(spoken=now, spoken_area=t['object']['area_ratio'], position=t['object']['position'],
                     spoken_urgent=bool(t.get('urgent')))
            self.sequence += 1
            self.last_alert = now
            obj = t['object']
            position = 'ahead' if obj['position'] == 'center' else obj['position']
            urgent = bool(t.get('urgent'))
            if not urgent:
                self.info_spoken[(obj['label'], obj['position'])] = now
            self.event = dict(id=self.sequence, ts=now, text=f"{obj['label'].capitalize()} {position}.",
                              urgent=urgent, kind='urgent' if urgent else 'info', label=obj['label'])
        return self.event
