"""Public synthetic smoke tests for the interactive marine benchmark.

These tiny bugs exercise the runner. They are unsuitable for model selection.
Both sets of checks and every reference fix are public. The "hidden" field
only exercises the runner's separation of agent-visible and final checks.
"""


def _case(slug, domain, task, contract, incident, signature, faulty, fixed, public, hidden):
    def module(expression):
        return f"def {signature}:\n    return {expression}\n"

    def script(checks):
        return "import solution\n\n" + "".join(f"assert solution.{check}\n" for check in checks)

    return {
        "id": slug,
        "domain": domain,
        "task": task,
        "files": {
            "solution.py": module(faulty),
            "interface.md": contract + "\n",
            "incident.csv": incident + "\n",
        },
        "public": script(public),
        "hidden": script(hidden),
        "reference": module(fixed),
    }


def cases():
    """Return fresh fixtures so a patch in one smoke run cannot affect another."""
    return [
        _case(
            "swell-envelope", "world-model",
            "The simulated swell extremes disagree with the wave buoy. Fix the envelope.",
            "Return [trough, crest] symmetric about mean. Height is crest to trough in meters.",
            "mean,height,trough,crest\n0,0,0,0\n1,2,0,2",
            "bounds(mean, height)",
            "[mean - height, mean + height]",
            "[mean - height / 2, mean + height / 2]",
            ["bounds(0, 0) == [0, 0]", "bounds(1, 2) == [0, 2]"],
            ["bounds(-1, 0.5) == [-1.25, -0.75]", "bounds(4, 3) == [2.5, 5.5]"],
        ),
        _case(
            "tidal-flats", "world-model",
            "Our tide replay floods a dry shoal. Correct the water depth calculation.",
            "Bed and tide are elevations above the same datum. Dry cells have zero depth.",
            "bed_m,tide_m,depth_m\n-2,1,3\n2,1,0",
            "depth(bed, tide)",
            "abs(tide - bed)",
            "max(0, tide - bed)",
            ["depth(-2, 1) == 3", "depth(2, 1) == 0"],
            ["depth(-1, -2) == 0", "depth(0.5, 0.5) == 0", "depth(-4, -1) == 3"],
        ),
        _case(
            "survey-folds", "learning",
            "Frames from a single reef survey appear in several training folds. Fix the split.",
            "Each row is [survey_id, frame_id]. Assign folds by survey ID modulo k, in row order.",
            "survey_id,frame_id,k,fold\n11,0,3,2\n11,1,3,2",
            "folds(rows, k)",
            "[frame % k for survey, frame in rows]",
            "[survey % k for survey, frame in rows]",
            ["folds([[11, 0], [11, 1]], 3) == [2, 2]", "folds([], 3) == []"],
            ["folds([[7, 8], [4, 2], [7, 9]], 4) == [3, 0, 3]", "folds([[5, 9]], 1) == [0]"],
        ),
        _case(
            "hydrophone-gain", "learning",
            "The audio augmentation saturates hydrophone clips. Correct its gain.",
            "Scale signed pressure amplitudes by the requested gain in dB. Do not clip.",
            "pressure,gain_db,augmented_pressure\n-0.01,20,-0.1\n0.4,0,0.4",
            "augment(samples, db)",
            "[v * 10 ** (db / 10) for v in samples]",
            "[v * 10 ** (db / 20) for v in samples]",
            ["augment([0.4], 0) == [0.4]", "augment([-0.01, 0], 20) == [-0.1, 0]"],
            ["augment([1, -1], -20) == [0.1, -0.1]", "augment([2], 40) == [200]"],
        ),
        _case(
            "echo-range", "perception-estimation",
            "The sonar reports implausible ranges at a surveyed pier. Repair the conversion.",
            "Elapsed time spans transmission to reception of the same echo. Return meters.",
            "elapsed_ms,sound_mps,range_m\n0,1500,0\n10,1500,7.5",
            "distance(elapsed_ms, sound_mps)",
            "elapsed_ms * sound_mps / 1000",
            "elapsed_ms * sound_mps / 2000",
            ["distance(0, 1500) == 0", "distance(10, 1500) == 7.5"],
            ["distance(25, 1480) == 18.5", "distance(2.5, 1520) == 1.9"],
        ),
        _case(
            "beacon-color", "perception-estimation",
            "The navigation light classifier confuses blue reflections with red lights.",
            "A red light requires a strictly dominant red channel. Use the logged channel order.",
            "blue,green,red,is_red\n10,25,200,1\n220,30,40,0",
            "is_red(pixel)",
            "pixel[0] > max(pixel[1], pixel[2])",
            "pixel[2] > max(pixel[0], pixel[1])",
            ["is_red([10, 25, 200]) is True", "is_red([20, 20, 20]) is False"],
            ["is_red([220, 30, 40]) is False", "is_red([0, 90, 90]) is False",
             "is_red([10, 11, 12]) is True"],
        ),
        _case(
            "bilge-relay", "control-evaluation",
            "The bilge pump cycles repeatedly during a drain test. Fix the relay.",
            "Turn on at or above high and off at or below low. Hold state in between. low < high.",
            "was_on,level_mm,low,high,on\n0,80,30,80,1\n1,65,30,80,1\n1,30,30,80,0",
            "relay(was_on, level, low, high)",
            "level >= high",
            "level >= high or (was_on and level > low)",
            ["relay(False, 80, 30, 80) is True", "relay(True, 65, 30, 80) is True"],
            ["relay(True, 21, 20, 50) is True", "relay(True, 20, 20, 50) is False",
             "relay(False, 49, 20, 50) is False"],
        ),
        _case(
            "distress-recall", "control-evaluation",
            "Reviewers counted missed distress calls but recall stayed perfect. Fix the metric.",
            "Return the fraction of actual distress calls detected. Return None if none occurred.",
            "hits,false_alarms,misses,recall\n3,0,1,0.75\n2,2,0,1",
            "recall(hits, false_alarms, misses)",
            "hits / (hits + false_alarms) if hits + false_alarms else None",
            "hits / (hits + misses) if hits + misses else None",
            ["recall(3, 0, 1) == 0.75", "recall(0, 0, 0) is None"],
            ["recall(0, 2, 0) is None", "recall(0, 0, 7) == 0", "recall(2, 2, 0) == 1"],
        ),
    ]
