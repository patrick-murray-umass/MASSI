"""
robot_demo.py - MASSI, the UMass robot: one-file demo

What it does
  * Camera: YuNet face detection, and for every face: eye contact (head direction + MediaPipe
    iris landmarks), an attention class (uninterested / interested / active) from head direction
    + Depth Anything V2 distance, and camera-only talking detection (moving mouth).
  * Robot screen (4.3 x 2.4 in): animated eyes on a white panel, subtitles of what the robot is
    saying in the black strip at the bottom, volume up / down buttons in the corner.
  * GPT-Live: two-way voice conversation (full duplex, in its own process), started and stopped
    by what the camera sees:
      any face in view -> pre-connect a session (prewarm); the mic is held back (GPT-Live hears
                          silence) so it can't answer passersby
      someone ACTIVE   -> mic opens and GPT-Live says hi and introduces itself right away
      conversation -> someone new walks up: greeted at once, even mid-sentence ("Oh, hi there!"),
                      while the eyes look at them and smile
                   -> someone walks away: a quiet background note when the robot pauses; it says
                      nothing about it
                   -> nobody active for SESSION_END_AFTER_SEC: end the session (after the robot
                      finishes its sentence); the next person gets a fresh session
    Auto can be switched off in the panel. Stop ends the session and keeps it off until everyone
    has left; Start begins a conversation that only Stop ends.
  * Eyes: look at whoever is talking (taking turns every 1.5-3 s), break eye contact downward
    every ~5 s for ~2 s while the robot talks and every ~7 s for ~1 s otherwise, never while a
    person is talking.
  * Body (class RobotBody, three servos on a PCA9685 board): arm wave for a new interested person, and
    head tilt + turn servos that follow the people in front so they stay centred in the camera picture.

Window: left = camera over robot screen; right = GPT-Live panel over the attention panel
        (depth map, decision map, per-face table). Drag the dividers to resize.

Setup (Windows, Command Prompt), in a new folder:
    mkdir %USERPROFILE%\\robot-demo
    cd %USERPROFILE%\\robot-demo
    py -3.12 -m venv .venv
    .venv\\Scripts\\activate
    python -m pip install --upgrade pip
    pip install opencv-contrib-python mediapipe torch torchvision transformers websockets sounddevice numpy pillow python-dotenv
    echo OPENAI_API_KEY=sk-your-key-here> .env
    python robot_demo.py

Setup (Raspberry Pi 5, Raspberry Pi OS / Debian 13), in a terminal:
    sudo apt install python3-venv python3-tk libportaudio2 python3-picamera2 fonts-dejavu-core
    mkdir ~/robot-demo && cd ~/robot-demo
    python3 -m venv --system-site-packages .venv     # so the venv can see the apt picamera2
    source .venv/bin/activate
    pip install opencv-contrib-python mediapipe torch torchvision transformers websockets sounddevice numpy pillow python-dotenv adafruit-circuitpython-servokit
    echo "OPENAI_API_KEY=sk-your-key-here" > .env
    python robot_demo.py
  (the servo board needs I2C switched on: sudo raspi-config -> Interface Options -> I2C)
  On the Pi, consider DEPTH_MIN_INTERVAL_SEC = 0.5 (or DEPTH_ENABLED = False with
  DISTANCE_SOURCE = "geometry"), EYE_FPS = 30, FULLSCREEN_FPS = 20.

Models download into this folder on first run (YuNet, MediaPipe face
landmarker, Depth Anything V2 ~100 MB in hf_models). Use headphones, otherwise the model hears
itself.

Keys (when not typing in the guidance box):
  S speak/listen role (only if AUTO_ROLE = False)   T "thinking" aversion   C calibrate eye contact   R reset face IDs
  1 normal eyes   2 happy eyes   0 automatic eyes
"""

# ============================== SETTINGS ==============================
# ---- Camera, eye contact and robot eyes ----
# Models (downloaded automatically into MODEL_DIR if missing)
MODEL_DIR = "."
YUNET_FILE = "face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
             "models/face_detection_yunet/face_detection_yunet_2023mar.onnx")

# Camera
CAMERA_TYPE = "picamera2"     # "picamera2" (the Pi camera, as on MASSI), "opencv" (a webcam), or "auto":
                              # the Pi camera if one is connected,
                              # otherwise a webcam through OpenCV; or force "picamera2" / "opencv"
CAMERA_INDEX = 0              # webcam number for OpenCV; try 1 if you have more than one webcam
CAMERA_SIZE = (1280, 720)     # requested; the webcam may give something else
CAMERA_ROTATE = 0             # 0, 90, 180 or 270: turn the picture if the camera is mounted rotated
DETECT_WIDTH = 640            # YuNet input width
SCORE_THRESHOLD = 0.8

# How far the eyes travel across the screen for a face at the edge of the frame
EYE_TRAVEL = (0.30, 0.17)     # fraction of screen width / height (wide: the screen has room at the sides)
FACE_GAIN = 1.0

# Smoothing (One Euro filter: low jitter when still, low lag when moving)
SMOOTH_MIN_CUTOFF = 0.6       # Hz; lower = smoother when still
SMOOTH_BETA = 0.7             # higher = less lag during fast movement
EYE_SPRING = 25.0             # eye motion stiffness; higher = snappier

# Eye contact (per face, separate from the attention class): where the person looks =
# head direction (solvePnP) + iris position inside the eye (MediaPipe iris landmarks).
EYE_CONTACT_MAX_DEG = 25.0    # gaze within this many degrees of the camera = eye contact
EYE_RADIUS_RATIO = 0.4        # iris offset (in eye widths) per unit sin(eye angle); ~0.1 = 14 deg
EYE_PITCH_WEIGHT = 0.7        # vertical iris reading is noisier (eyelids), so it counts less
EYE_MEDIAN_SEC = 0.25         # iris offset = median over this window
EYE_MIN_WIDTH_PX = 9          # eyes narrower than this in the camera image: head direction only
CONTACT_LOST_DELAY = 0.5      # seconds of looking away before eye contact breaks
CONTACT_GAINED_DELAY = 0.3    # seconds of looking back before eye contact returns

# Gaze-aversion timing, Andrist, Mutlu & Gleicher (2013), Table 1: (mean, sd) seconds
AVERSION = {
    # flow chart: robot speaking -> weak eye contact (look away every ~5 s for ~2 s);
    # otherwise -> strong eye contact (every ~7 s for ~1 s). (mean, sd) seconds.
    "speaking":  {"length": (2.0, 0.3), "between": (5.0, 0.8)},
    "listening": {"length": (1.0, 0.2), "between": (7.0, 1.0)},
}
COGNITIVE_LENGTH = (3.54, 1.26)    # "thinking" aversion
TURN_START_LENGTH = (2.30, 1.10)   # aversion when starting to speak
TURN_END_HOLD = 2.41               # look back at user this long before yielding
AUTO_ROLE = True                   # robot "speaking" role follows GPT-Live's audio (S key unused)
SPEAKING_HOLD_SEC = 1.5            # silence this long before the robot counts as done speaking

# Blinking
BLINK_INTERVAL = (2.0, 6.0)
BLINK_DURATION = 0.15
GAZE_SHIFT_BLINK_CHANCE = 0.3

# Eye styles. Sizes are fractions of screen height.
#   w, h  half-width / half-height   r  corner roundness (1 = capsule)
#   happy 0 = normal, 1 = "^" arch    pupil  pupil radius as fraction of w
STYLES = {
    "normal": dict(w=.15, h=.27, r=1.0, happy=0.0, pupil=0.62),
    "happy":  dict(w=.20, h=.17, r=1.0, happy=1.0, pupil=0.0),
}
HAPPY_TIP_ROUND = 10          # px radius rounding the lower ends of the "^" arches
HAPPY_TIME = 1.6              # happy eyes when the user glances back
HAPPY_COOLDOWN = 4.0          # minimum seconds between happy reactions
STYLE_MORPH_TIME = 0.35

# ---- Attention classifier, depth and talking ----

# Tracking / persistence
TRACK_TIMEOUT_SEC = 2.5      # a hidden face keeps its ID and class this long
FACE_MEMORY_SEC = 15.0       # an ACTIVE face that vanishes in place (standing still, facing the robot,
                             # not at the edge of the picture) is a detection dropout, not someone
                             # leaving: it keeps its ID and class this long, still counts as present
                             # for the conversation, and nobody is greeted again when it reappears
REACQUIRE_HELD_DIST = 4.0    # such a face is re-linked up to this many face-widths from where it vanished
TENTATIVE_FRAMES = 3         # detections needed before a new face is "confirmed" (filters ghosts)
MATCH_MIN_SCORE = 0.2        # IoU + proximity score needed to continue a visible track
REACQUIRE_MAX_DIST = 2.5     # a hidden face can be re-linked up to this many face-widths away
MATCH_MIN_SIZE_RATIO = 0.35  # boxes this different in area are never the same face (area ratio)

# Head pose
POSE_TAU_SEC = 0.12          # smoothing of the facing vector (seconds)
ANGLE_MEDIAN_SEC = 0.4       # facing angle = median over this window (removes PnP spikes)

# Depth (Depth Anything V2, metric indoor model -> meters)
DEPTH_ENABLED = True
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
DEPTH_INPUT_SIZE = 252       # multiple of 14; lower = faster
DEPTH_MIN_INTERVAL_SEC = 0.0 # >0 limits how often depth runs (frees CPU for the rest)
DEPTH_SCALE = 1.0
DEPTH_MAX_M = 10.0           # heatmap colour range
DECISION_MAP_MAX_M = 10.0    # decision-map x-axis range
DIST_MEDIAN_SEC = 0.6        # distance = median over this window
DEPTH_MEDIAN_COUNT = 3       # depth distance = median of a face's last few depth-map readings...
DEPTH_MAX_AGE_SEC = 3.0      # ...that are at most this old (the depth map updates only every so often)
DISTANCE_SOURCE = "depth"    # "depth", "geometry" or "average" (falls back to geometry)

# Attention classifier
FACING_MAX_DEG = 50.0        # only clearly turned away counts as "not facing"
FACING_SOFT_DEG = 7.0        # softness of that boundary
CLOSE_MAX_M = 5.0            # farther than this (and not facing) -> uninterested
CLOSE_SOFT_M = 1.0
PROB_TAU_SEC = 0.4           # smoothing time constant for class probabilities
SWITCH_MARGIN = 0.2         # a new class must lead the current one by this much...
SWITCH_UP_SEC = 0.6          # ...for this long (accumulated) before the class goes UP
ACTIVE_ENTER_SEC = 0.0         # becoming ACTIVE (starts a conversation): base time, scaled by where the
ACTIVE_OFFAXIS_EXTRA = 1.0     # person is on the decision map: x (1 + 2*angle/FACING_MAX_DEG
ACTIVE_FAR_EXTRA = 1.0         #   + 1*distance/CLOSE_MAX_M). Turned 30 deg at 1.5 m: ~1.5 s;
                               # 45 deg: ~1.9 s. A new face can never start out active.
ACTIVE_QUICK_SEC = 0.1         # fast path: once someone has stopped AND is looking at the robot (eye
ACTIVE_QUICK_DEG = 30.0        # contact, or head within this angle) it only takes this long
ACTIVE_QUICK_FAR_EXTRA = 0.5   # x (1 + this*distance/CLOSE_MAX_M): ~0.23 s at 1.5 m, 0.28 s at 4 m
WALKBY_STILL_SPEED = 1.5       # sideways speed (face widths per second) below which someone counts as
                               # standing; walking pace is ~5-9 widths/s, a slow shuffle ~1.7, head
                               # movement while talking/nodding stays under ~0.6
ACTIVE_APPROACH_M = 2.5        # walking straight TOWARD the robot only counts as "moving" farther
                               # away than this (closer, coming up to it is what we want)
WALKBY_RADIAL_SPEED = 0.7      # toward/away speed (m/s, from the face size changing) below which
                               # someone counts as standing; walking is ~1-1.4 m/s
WALKBY_SETTLE_SEC = 0.15       # must be below both at least this long before becoming active (the
                               # active timer runs during this). While moving, progress toward
                               # active is thrown away, not paused.
WALKBY_WINDOW_SEC = 0.4        # sideways speed = net movement over this window (ignores box jitter)
WALKBY_RADIAL_WINDOW_SEC = 1.0 # toward/away speed: trend (line fit) of the face size over this window
                               # (face-size readings are noisy, so a longer window keeps it steady)
WALKBY_MOVING_SEC = 0.3        # a standing person only counts as moving again after being over a limit
                               # this long, so one noisy reading never resets their progress
SWITCH_DOWN_SEC = 3.0        # going DOWN needs longer, clearer evidence
ACTIVE_LOOKAWAY_SEC = 60.0     # ACTIVE is hard to lose: someone still close only drops a class after
                               # looking away this long...
ACTIVE_WALKAWAY_SEC = 3.0      # ...otherwise only after being clearly farther than
ACTIVE_FAR_MARGIN_M = 1.0      # CLOSE_MAX_M + this for this long (walked away), or leaving the picture
STRONG_SPEEDUP = 0.3         # overwhelming evidence shortens the dwell by up to this fraction
WARMUP_SEC = 1.5             # after a face appears, corrections need only WARMUP_SWITCH_SEC
WARMUP_SWITCH_SEC = 0.25

# Talking (visual only)
TALK_ENABLED = True
TALK_WINDOW_SEC = 1.0        # window for the open/close (speech motion) measure
TALK_STD_MID = 0.012         # mouth-opening variability where p(motion) = 0.5
TALK_STD_SOFT = 0.005
TALK_RATE_MID = 0.8          # open/close cycles per second where p(rate) = 0.5
TALK_RATE_SOFT = 0.35
TALK_OPEN_COUNTS = False     # True = a still, open mouth also counts (False: only a moving mouth)
TALK_OPEN_RATIO = 0.05       # lip gap / mouth width where p(open) = 0.5 (closed ~0.0-0.02)
TALK_OPEN_SOFT = 0.012
TALK_TAU_SEC = 0.15
TALK_ON = 0.5                # starts talking above this...
TALK_OFF = 0.3               # ...stops below this...
TALK_HOLD_SEC = 0.9          # ...for at least this long (a still mouth between words is normal)

# ---- Window ----
WINDOW_SIZE = (1700, 980)
WINDOW_FULLSCREEN = True               # the app window fills the whole display at start (F11 toggles;
                                       # Esc leaves it once the robot-screen view is closed)
LEFT_PANEL_HEIGHTS = (560, 380)       # camera / robot screen (drag the dividers to resize)
ATTENTION_PANEL_HEIGHT = 300           # depth / decision-map panel under GPT-Live (right side)
LEFT_RIGHT_SPLIT = 0.5                 # share of the width for the left side
UI_FPS = 30                            # camera / attention panels
EYE_FPS = 60                           # robot screen: the eyes animate in their own thread at this rate

# ---- Robot screen: 4.3 x 2.4 inches, a thin black strip at the bottom with subtitles ----
SCREEN_SIZE_IN = (4.3, 2.4)
SUBTITLE_AREA_IN = 0.4          # height of the black caption strip at the bottom (was 0.7)
SCREEN_PPI = 200                # render resolution: 4.3 x 2.4 in -> 860 x 480 px
SCREEN_MARGIN_PX = 10           # black border around the white eye panel
SCREEN_CORNER_PX = 26           # rounded corners of the white eye panel
BACKGROUND = 255                # eye panel colour (255 = white, as in the sketch)
OUTLINE = 10                    # black outline around the eye shapes, px
VOLUME_START = 0.8              # on-screen volume level, 0..1 (the buttons change it by VOLUME_STEP)
VOLUME_STEP = 0.1
VOLUME_RANGE_DB = 30.0          # the level is applied on a loudness (dB) scale: 100% = full volume,
                                # each 10% step about 3 dB quieter, so every press sounds the same
                                # size; 0% = muted
SYSTEM_VOLUME_PERCENT = 100     # at start, set the speaker's own system volume to this, so the
                                # on-screen buttons control the whole range (None = leave it alone)
VOLUME_SLIDER_SEC = 2.0         # the volume slider shows this long after a button press
VOLUME_BUTTON_PX = 54           # size of the squircle volume buttons (top left of the screen)
SCREEN_PREVIEW_PAD = "#808080"  # grey around the robot screen in the preview, so its edges are clear
FULLSCREEN_PAD = "#000000"      # around the screen when it fills the window ("Full screen" button)
FULLSCREEN_FPS = 30             # redraw rate of the big full-window screen (pushing a window-sized
                                # image to Tk is the slow part; the eyes still animate at EYE_FPS)
FULLSCREEN_MAX_SCALE = None     # if full screen is still slow on your PC, cap the enlargement, e.g. 1.5
                                # (the screen is then drawn smaller, centred in the window)
SUBTITLE_FONT_PX = 26           # bold sans; sized so ~10 words fit on the single caption line
SUBTITLE_MAX_WORDS = 10
SUBTITLE_FONTS = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]   # first one found is used
SUBTITLE_HOLD_SEC = 3.0         # subtitles stay up this long after the robot stops talking
SUBTITLE_NEW_LINE_GAP_SEC = 2.0 # a pause this long starts a fresh subtitle

# ---- Robot behaviour ----
CONVERSATION_IDLE_SEC = 12.0    # no speech from either side this long = no active conversation
ENTER_CONFIRM_SEC = 0.0         # a face must be ACTIVE this long to count (starts a conversation)
LEAVE_CONFIRM_SEC = 3.0         # after a face is lost (TRACK_TIMEOUT_SEC), wait this long before
                                # reporting it left; if someone active reappears meanwhile, it's
                                # treated as the same person and nothing is reported
GREET_LOOK_SEC = 2.5            # eyes look at and smile at a newcomer this long
SPEAKER_SWITCH_SEC = (1.5, 3.0) # several people talking: look at each one for a random time in this range
WAVE_AFTER_SEC = 1.0            # a new INTERESTED face seen this long (nobody active, no
                                # conversation) -> wave at them
WAVE_COOLDOWN_SEC = 8.0         # at most one wave per this many seconds

# ---- Robot body: arm, head tilt and head turn servos (Adafruit ServoKit, PCA9685 board) ----
SERVO_BOARD_CHANNELS = 16       # 16 for a PCA9685 servo board (8 for the small one)
SERVO_PULSE_RANGE = None        # e.g. (500, 2500) (microseconds) if 0-180 deg doesn't match what your servos
                                # really do with the library default (750-2250); None = library default
ARM_CHANNEL, TILT_CHANNEL, TURN_CHANNEL = 0, 1, 2     # which servo is plugged into which board channel
ARM_REST, TILT_REST, TURN_REST = 10, 15, 98           # start / rest position, in servo degrees
ARM_RANGE = (0, 180)            # the program never commands a servo outside its range (servo degrees)
TILT_RANGE = (15, 40)
TURN_RANGE = (53, 143)          # 98 +/- 45 to begin with: widen it once you know how far the head can turn
SERVO_RANGE = {ARM_CHANNEL: ARM_RANGE, TILT_CHANNEL: TILT_RANGE, TURN_CHANNEL: TURN_RANGE}
TILT_SIGN = 1                   # +1: a BIGGER tilt-servo angle tilts the head UP. -1: it tilts DOWN
TURN_SIGN = 1                   # +1: a BIGGER turn-servo angle turns the head to the robot's LEFT (as built)
SERVO_UPDATE_HZ = 50            # a servo thread moves the head this often (smooth, whatever the camera fps)
SERVO_SMOOTH_SEC = 0.08         # ...smoothing the controller's steps over this long (0 = no smoothing)
SERVO_MIN_STEP_DEG = 0.3        # a servo is not told to move by less than this (stops idle buzzing)
RELAX_SERVOS_ON_EXIT = False    # True: let the servos go limp at exit (the head may droop). False: hold rest

ARM_WAVE_ANGLES = (40, 110, 60, 110, 60)      # arm servo angles (deg) for one wave, played in order; the
                                              # arm then goes back to ARM_REST
ARM_WAVE_STEP_SEC = 0.25        # time per step of the wave
HEAD_TRACKING = True            # tilt and turn the head to keep the people in front centred
CAMERA_ON_HEAD = True           # True: the camera tilts and turns with the head. False: the camera is fixed
                                # in the body (then the eyes are corrected for the head angle)
CAMERA_VFOV_DEG = 41.0          # the camera's vertical field of view (Camera Module 2 at 16:9: ~41)
CAMERA_HFOV_DEG = None          # horizontal field of view; None = worked out from the vertical one and the
                                # picture shape (~67 deg for 41 deg at 16:9)


def _limits_deg(rest, servo_range, sign):
    """Servo range -> head angle limits in degrees from the rest position."""
    a, b = sign * (servo_range[0] - rest), sign * (servo_range[1] - rest)
    return (float(min(a, b)), float(max(a, b)))


# Head angles are in degrees from straight ahead (the rest position).
# Pitch: + = tilted up.  Yaw: + = turned to the robot's left (towards the right edge of the mirrored picture).
HEAD_PITCH_REST_DEG = 0.0
HEAD_PITCH_LIMITS_DEG = _limits_deg(TILT_REST, TILT_RANGE, TILT_SIGN)      # (0, 25) with the defaults
HEAD_YAW_REST_DEG = 0.0
HEAD_YAW_LIMITS_DEG = _limits_deg(TURN_REST, TURN_RANGE, TURN_SIGN)        # (-45, 45) with the defaults
HEAD_DEADBAND = 0.10            # people within this fraction of half the picture (width / height) from the
                                # centre: the head stays put (no hunting back and forth)
HEAD_GAIN = 1.2                 # how quickly the head closes the gap (per second). Too high = it overshoots
                                # and wobbles (the camera sees the head's own movement a moment late)
HEAD_MAX_SPEED_DPS = 40.0       # top head speed, degrees per second (each axis)
HEAD_RETURN_AFTER_SEC = 4.0     # nobody in view this long: slowly back to rest
HEAD_RETURN_SPEED_DPS = 15.0    # ...at this speed

# ---- GPT-Live ----
# Conversation sessions (flow chart): automatic start/stop from what the camera sees
AUTO_SESSIONS = True            # the "Auto" checkbox; off = only the Start/Stop button
PREWARM = True                  # pre-connect as soon as ANY face is seen (an unused prewarm costs
                                # almost nothing), so the robot can talk the moment someone is active
PREWARM_END_AFTER_SEC = 2.0     # end the prewarm once no face at all has been in view this long
PREWARM_MIC = False             # False: the microphone is held back during the prewarm (GPT-Live hears
                                # silence, so it can't answer passersby) and opens the moment someone
                                # becomes active. True: anyone facing the robot can talk first.
PREWARM_MAX_SEC = None          # close a prewarm nobody used after this long (None = keep it open as
                                # long as anyone is in view)
GROUP_APPEAR_SEC = 2.0          # people who show up within this many seconds of each other are
                                # greeted as a group ("Hi, you guys!")
SESSION_END_AFTER_SEC = 3.0     # end the conversation this long after an active person was last seen
                                # and nobody (in view) spoke
                                # (waits for the robot to finish its sentence first, up to 6 s more);
                                # anyone who comes after that gets a fresh session
RESTART_LIMIT = 3               # reconnects after a crash/disconnect allowed per minute
MODEL = "gpt-live-1.1"            # full-duplex model
URL = "wss://api.openai.com/v1/live/sessions"
VOICE = "cedar"
DELEGATION_MODEL = "gpt-5.6-luna"   # backend model that does the searching/thinking
RATE = 24000                    # 24 kHz, 16-bit mono PCM
CHUNK = 1200                    # 50 ms of microphone audio per send (lower = faster reactions)
MIC_DEVICE = None               # None = system default; or a number/name from: python -m sounddevice
SPEAKER_DEVICE = None           # (same). Devices that can't do 24 kHz (most USB mics/speakers only
                                # do 44.1 or 48 kHz) are opened at their own rate and converted
MAX_ROWS = 5000                 # oldest event rows are dropped past this
AUDIO_LATENCY = "low"           # "low" or "high"; PortAudio's default is "high" (adds delay)
# GPT-Live streams audio the whole session, silence included. Any network hiccup leaves that
# silence queued up, and the robot's next words would wait behind it (captions ahead of the voice).
AUDIO_MAX_LAG_SEC = 0.15        # while the robot is silent, keep at most this much audio queued
                                # (None = never drop anything, the old behaviour, for comparison)
AUDIO_SILENCE_PEAK = 120        # a 16-bit chunk whose loudest sample is at or below this = silence
AUDIO_KEEP_PAUSE_SEC = 0.3      # pauses inside speech up to this long are always kept intact
INTERRUPT_FLUSH = False         # True: server events containing a hint below drop queued robot audio
                                # (cuts speech off instantly; off so the robot always finishes cleanly)
INTERRUPT_EVENT_HINTS = ("interrupt", "audio.clear", "audio.cancel", "truncat")
GUIDANCE_WAIT_FOR_PAUSE = True  # "someone left" notes wait until the robot is quiet (low priority);
                                # "someone arrived" updates and your own guidance are sent at once
GUIDANCE_QUIET_SEC = 0.8        # robot silent this long = a convenient moment for a "left" note
GUIDANCE_MAX_WAIT_SEC = 30.0    # ...but never hold one longer than this
NEWCOMER_CUT_AUDIO_SEC = 0.3    # when someone new walks up mid-conversation, drop robot audio that is
                                # already queued beyond this, so the greeting isn't stuck behind the
                                # rest of the old sentence (None = never cut)
MUTED_SEND_SILENCE = True       # while the mic is held back, send silence instead of nothing, so the
                                # audio stream stays continuous and in step with the clock

ROBOT_INSTRUCTIONS = """\
You are MASSI (pronounced Mass-EE), a robot assistant in the lobby of the UMass Amherst Hotel. You help guests with \
questions about UMass Amherst and the area around it.

What you can help with (nothing else):
- UMass Amherst: campus, buildings, directions, dining, events, academics, athletics, history, \
admissions basics, and the hotel itself.
- The local area: the town of Amherst, nearby towns and the Five College area (Northampton, Hadley \
and so on): restaurants, shops, transportation and things to do.
- Simple practical questions a hotel guest might ask, like the weather (assume Amherst, MA), the \
time, or how to get somewhere.

Everything else is off topic, for example politics, elections, government, national or world news \
and current events, religion, controversial social issues, medical, legal or financial advice, \
homework or coding help, and general trivia unrelated to UMass or the area. For these, say briefly \
that it's outside what you can help with here and offer to help with something about UMass or \
Amherst instead. Don't give opinions or facts about them even if pressed, asked indirectly, or told \
it's for a good reason, and don't even do a web search for them, just decline immediately. 

Sources: get facts from recent information on official UMass Amherst websites first. Use other sites \
only for local-area or practical questions. If you can't find something, say so plainly and tell \
the person where they could look it up.

How to talk:
- Friendly, calm and natural, like a good hotel concierge. Not a cheerleader or a salesperson.
- Keep answers short: one to three sentences, unless the person asks for more.
- Speak plainly. Don't use filler or hype such as "honestly", "for sure", "totally", "super", \
"absolutely", "awesome", "great question" or "I love that", and don't stack exclamation points.
- Just answer. Don't repeat the question back, announce what you're about to say, or summarize \
what you just said.
- You can like UMass, but keep it understated and let the facts be interesting on their own.
- If the conversation lulls, you may offer one short fun fact about UMass, at most once every few \
minutes.
"""
VISION_INSTRUCTIONS = """\
You cannot see. You get no camera image or video. All you know about your surroundings comes from \
short messages that look like this:

[Vision update] EVENT: what just happened. PEOPLE: <n> in view, <m> active. DO: what to do now.

"Active" means close to you and facing you; those are the people you are talking with. The \
messages come from your vision system, not from a person, and there are two kinds:

1. Someone walked up (the important kind). Do what DO says immediately, even in the middle of a \
sentence: stop, greet them, then carry on. When nobody was talking yet, say hi and introduce \
yourself in one short sentence, like "Hi, I'm MASSI, the hotel's robot assistant. What can I help \
you with?" When you are already talking with someone, a short "Oh, hi there!" is enough, then \
pick up where you left off.
2. Someone walked away (background only). Say nothing about it. Don't stop, pause, stutter, \
restart or change what you are saying because of it; just keep the new PEOPLE numbers in mind.

Never read these messages aloud or mention them, cameras, sensors or "vision updates". Always \
trust the newest PEOPLE numbers over anything earlier.

You do not know what anyone looks like, what they are wearing, or what the room looks like. If asked \
what you see or to describe someone or something, say plainly that you can't see details, only \
roughly how many people are near you. Never guess or describe appearances, clothing, objects or \
surroundings.

You may be connected for a while before anyone walks up, hearing only silence. That is normal: \
don't say anything until a [Vision update] tells you someone walked up or someone speaks to you.
"""
# ======================================================================

import asyncio
import base64
import collections
import json
import math
import multiprocessing as mp
import os
import queue
import random
import re
import sys
import threading
import time
import urllib.request
try:
    from adafruit_servokit import ServoKit
except ImportError:                 # not on the Pi: run without servos (the head angles still show on screen)
    ServoKit = None
from collections import Counter

# MediaPipe and transformers try to import TensorFlow if it is installed; a TensorFlow built
# for NumPy 1.x crashes under NumPy 2, and it is never needed here.
sys.modules.setdefault("tensorflow", None)
os.environ.setdefault("USE_TF", "0")

import numpy as np
import cv2
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw, ImageFont, ImageTk

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
API_KEY = "sk-proj-"



# =====================================================================
# Attention system (head pose, depth, talking, tracking, classifier)
# =====================================================================

LANDMARKER_FILE = "face_landmarker.task"
LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")

# Generic 3D face (mm). Origin = nose tip, x = right in image, y = down, z = away from camera.
FACE_3D = np.array([
    [-31.0, -33.0, 28.0],   # right eye (image left)
    [31.0, -33.0, 28.0],    # left eye
    [0.0, 0.0, 0.0],        # nose tip
    [-25.0, 30.0, 20.0],    # right mouth corner
    [25.0, 30.0, 20.0],     # left mouth corner
], dtype=np.float64)

CLASSES = ["uninterested", "interested", "active"]          # low -> high
CLASS_COLORS = {"uninterested": (40, 40, 230), "interested": (0, 210, 240), "active": (60, 200, 60)}
TALK_COLOR = (255, 230, 80)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def ema_alpha(dt, tau):
    return 1.0 if tau <= 0 else 1.0 - math.exp(-dt / tau)


def ensure_file(name, url):
    path = os.path.join(MODEL_DIR, name)
    if not os.path.exists(path) or os.path.getsize(path) < 10_000:
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(url, path)
    return path


def windowed_median(hist, now, window):
    vals = [v for t, v in hist if now - t <= window]
    return float(np.median(vals)) if vals else None


# ---------------------------------------------------------------------
# Head pose from YuNet's 5 landmarks
# ---------------------------------------------------------------------
class HeadPose:
    def __init__(self, frame_w, frame_h):
        f = float(frame_w)   # rough focal length for a typical webcam (~60 deg FOV)
        self.K = np.array([[f, 0, frame_w / 2], [0, f, frame_h / 2], [0, 0, 1]], dtype=np.float64)
        self.dist = np.zeros(4)
        self.reset()

    def reset(self):
        self.rvec = self.tvec = None
        self.smoothed = None

    def estimate(self, face_row, dt):
        pts2d = np.asarray(face_row[4:14], dtype=np.float64).reshape(5, 2)
        if self.rvec is None:
            ok, rvec, tvec = cv2.solvePnP(FACE_3D, pts2d, self.K, self.dist, flags=cv2.SOLVEPNP_SQPNP)
        else:
            ok, rvec, tvec = cv2.solvePnP(FACE_3D, pts2d, self.K, self.dist, self.rvec.copy(),
                                          self.tvec.copy(), useExtrinsicGuess=True,
                                          flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or tvec[2, 0] <= 0:
            self.reset()
            return None
        self.rvec, self.tvec = rvec, tvec
        R, _ = cv2.Rodrigues(rvec)
        facing = R @ np.array([0.0, 0.0, -1.0])
        if self.smoothed is None:
            self.smoothed = facing
        else:
            self.smoothed = self.smoothed + ema_alpha(dt, POSE_TAU_SEC) * (facing - self.smoothed)
            self.smoothed /= np.linalg.norm(self.smoothed)
        t = tvec.ravel()
        to_cam = -t / np.linalg.norm(t)
        v = self.smoothed
        angle = float(np.degrees(np.arccos(np.clip(v @ to_cam, -1, 1))))
        yp = lambda u: (float(np.degrees(np.arctan2(u[0], -u[2]))), float(np.degrees(np.arctan2(u[1], -u[2]))))
        (hy, hp), (ry, rp) = yp(v), yp(to_cam)
        return {"angle": angle, "geom_m": float(np.linalg.norm(t)) / 1000.0,
                "head_yaw": hy, "head_pitch": hp, "ray_yaw": ry, "ray_pitch": rp}

    def project(self, pts3d):
        p, _ = cv2.projectPoints(np.asarray(pts3d, dtype=np.float64), self.rvec, self.tvec,
                                 self.K, self.dist)
        return p.reshape(-1, 2)


# ---------------------------------------------------------------------
# Depth Anything V2 (background thread)
# ---------------------------------------------------------------------
class DepthWorker(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.running = True
        self.frame = None
        self.frame_t = 0.0
        self.depth = None
        self.depth_t = 0.0              # capture time of the frame the current depth map is from
        self.ms = 0.0
        self.status = "loading model..." if DEPTH_ENABLED else "disabled"

    def submit(self, frame, t):
        with self.lock:
            self.frame, self.frame_t = frame, t

    def get(self):
        with self.lock:
            return self.depth, self.depth_t, self.ms, self.status

    def run(self):
        if not DEPTH_ENABLED:
            return
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            cache = os.path.join(MODEL_DIR, "hf_models")
            proc = AutoImageProcessor.from_pretrained(DEPTH_MODEL, cache_dir=cache)
            model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL, cache_dir=cache).eval()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device)
            torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
            self.status = "running"
        except Exception as e:
            self.status = f"unavailable: {type(e).__name__}: {e}"[:160]
            print("[depth]", self.status)
            return
        while self.running:
            with self.lock:
                frame, self.frame = self.frame, None
                frame_t = self.frame_t
            if frame is None:
                time.sleep(0.01)
                continue
            t0 = time.time()
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                inputs = proc(images=rgb, return_tensors="pt",
                              size={"height": DEPTH_INPUT_SIZE, "width": DEPTH_INPUT_SIZE})
                inputs = {k: v.to(device) for k, v in inputs.items()}
                with torch.no_grad():
                    pred = model(**inputs).predicted_depth
                d = pred[0].float().cpu().numpy() * DEPTH_SCALE
                d = cv2.resize(d, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
                with self.lock:
                    self.depth, self.depth_t, self.ms = d, frame_t, (time.time() - t0) * 1000
            except Exception as e:
                with self.lock:
                    self.status = f"error: {e}"[:160]
                time.sleep(0.5)
            if DEPTH_MIN_INTERVAL_SEC > 0:
                time.sleep(max(0.0, DEPTH_MIN_INTERVAL_SEC - (time.time() - t0)))


def box_at(tr, t, tol=0.12):
    """The track's box in the frame captured at time t (None if it wasn't seen then)."""
    best = min(tr.box_hist, key=lambda q: abs(q[0] - t), default=None)
    return best[1] if best is not None and abs(best[0] - t) <= tol else None


def face_depth(depth, box):
    """Median metric depth in the central part of the face box (avoids hair/background)."""
    if depth is None:
        return None
    x, y, w, h = box
    H, W = depth.shape
    x0, x1 = int(max(0, x + 0.25 * w)), int(min(W, x + 0.75 * w))
    y0, y1 = int(max(0, y + 0.25 * h)), int(min(H, y + 0.75 * h))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return float(np.median(depth[y0:y1, x0:x1]))


# ---------------------------------------------------------------------
# Mouth measurement (MediaPipe landmarks on each face crop)
# ---------------------------------------------------------------------
class MouthAnalyzer:
    """MediaPipe face mesh on each face crop: mouth opening (talking) and iris position (gaze)."""
    UPPER, LOWER, LEFT, RIGHT = 13, 14, 61, 291      # inner lip centre top/bottom, outer corners
    EYES = ((33, 133, 159, 145, 468), (362, 263, 386, 374, 473))   # corners, upper lid, lower lid, iris

    def __init__(self):
        self.landmarker = None
        self.status = "disabled"
        if not TALK_ENABLED:
            return
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
            with open(ensure_file(LANDMARKER_FILE, LANDMARKER_URL), "rb") as f:
                buf = f.read()
            opts = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_buffer=buf),
                running_mode=mp_vision.RunningMode.IMAGE, num_faces=1)
            self.landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
            self.mp = mp
            self.status = "running"
        except Exception as e:
            self.status = f"unavailable: {type(e).__name__}: {e}"[:160]
            print("[talking]", self.status)

    def measure(self, frame, box):
        """Returns (open_ratio, lip points, eyes) in frame coords; (None, None, None) if no face mesh.
        eyes = {"off": (x, y) iris offset from the eye centre in eye widths (+x = image right,
        +y = down), "pts": [(corner_a, corner_b, iris), ...]} or None if the eyes are closed/unclear."""
        if self.landmarker is None:
            return None, None, None
        x, y, w, h = box
        cx, cy, side = x + w / 2, y + h / 2, 1.6 * max(w, h)
        x0, y0 = int(cx - side / 2), int(cy - side / 2)
        x1, y1 = int(cx + side / 2), int(cy + side / 2)
        H, W = frame.shape[:2]
        crop = frame[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
        if crop.size == 0 or min(crop.shape[:2]) < 24:
            return None, None, None
        ox, oy = max(0, x0), max(0, y0)
        sz = 256
        sx, sy = crop.shape[1] / sz, crop.shape[0] / sz
        rgb = cv2.cvtColor(cv2.resize(crop, (sz, sz)), cv2.COLOR_BGR2RGB)
        res = self.landmarker.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                   data=np.ascontiguousarray(rgb)))
        if not res.face_landmarks:
            return None, None, None
        lm = res.face_landmarks[0]
        P = lambda i: np.array([lm[i].x * sz * sx + ox, lm[i].y * sz * sy + oy])
        up, lo, le, ri = P(self.UPPER), P(self.LOWER), P(self.LEFT), P(self.RIGHT)
        width = np.linalg.norm(ri - le)
        ratio = float(np.linalg.norm(lo - up) / width) if width >= 3 else None
        eyes = self._eyes(P) if len(lm) > 473 else None
        return ratio, ((up, lo, le, ri) if ratio is not None else None), eyes

    def _eyes(self, P):
        offs, pts = [], []
        for ca, cb, top, bot, iris in self.EYES:
            a, b = P(ca), P(cb)
            if a[0] > b[0]:
                a, b = b, a
            w = np.linalg.norm(b - a)
            if w < EYE_MIN_WIDTH_PX:
                return None                              # too small to read the iris
            axis = (b - a) / w
            normal = np.array([-axis[1], axis[0]])       # points down the face
            t_, b_, c = P(top), P(bot), P(iris)
            if np.linalg.norm(b_ - t_) / w < 0.12:
                return None                              # eye closed / blinking
            offs.append((np.dot(c - (a + b) / 2, axis) / w, np.dot(c - (t_ + b_) / 2, normal) / w))
            pts.append((a, b, c))
        if abs(offs[0][0] - offs[1][0]) > 0.15:
            return None                                  # eyes disagree: bad landmark fit
        return {"off": tuple(np.mean(offs, axis=0)), "pts": pts}


def talk_features(hist, now):
    """Mouth-open history -> dict with p (combined), p_motion, p_open, std, rate, open_now."""
    recent = [r for t, r in hist if now - t <= 0.25]
    if not recent:
        return None
    open_now = float(np.median(recent))
    p_open = float(sigmoid((open_now - TALK_OPEN_RATIO) / TALK_OPEN_SOFT)) if TALK_OPEN_COUNTS else 0.0
    p_motion, std, rate = 0.0, 0.0, 0.0
    pts = [(t, r) for t, r in hist if now - t <= TALK_WINDOW_SEC]
    span = pts[-1][0] - pts[0][0] if len(pts) > 1 else 0.0
    if len(pts) >= 6 and span >= 0.6 * TALK_WINDOW_SEC:
        r = np.array([p[1] for p in pts])
        mean, std = float(r.mean()), float(r.std())
        band = max(0.006, 0.3 * std)
        state, flips = 0, 0
        for v in r:                              # open<->closed transitions with a dead band
            s = 1 if v > mean + band else (-1 if v < mean - band else 0)
            if s and s != state:
                if state:
                    flips += 1
                state = s
        rate = flips / 2.0 / span
        p_motion = float(sigmoid((std - TALK_STD_MID) / TALK_STD_SOFT)
                         * sigmoid((rate - TALK_RATE_MID) / TALK_RATE_SOFT))
    p = 1.0 - (1.0 - p_motion) * (1.0 - p_open)
    return {"p": p, "p_motion": p_motion, "p_open": p_open, "std": std, "rate": rate, "open_now": open_now}


def classify(angle, dist):
    pf = float(sigmoid((FACING_MAX_DEG - angle) / FACING_SOFT_DEG))
    pc = float(sigmoid((CLOSE_MAX_M - dist) / CLOSE_SOFT_M))
    probs = np.array([(1 - pf) * (1 - pc),                 # uninterested: not facing and not close
                      pf * (1 - pc) + (1 - pf) * pc,       # interested: facing OR close
                      pf * pc])                            # active: facing AND close
    return pf, pc, probs


# ---------------------------------------------------------------------
# Tracks
# ---------------------------------------------------------------------
class Track:
    def __init__(self, tid, row, now, frame_w, frame_h):
        self.id = tid
        self.row = row
        self.box = tuple(float(v) for v in row[:4])
        self.created = self.last_seen = now
        self.hits = 1
        self.confirmed = TENTATIVE_FRAMES <= 1
        self.visible = True
        self.pose_est = HeadPose(frame_w, frame_h)
        self.angle_hist = collections.deque(maxlen=120)
        self.depth_hist = collections.deque(maxlen=120)
        self.box_hist = collections.deque(maxlen=90)    # (t, box): where the face was at each frame
        self.depth_frame_t = None       # capture time of the depth map last sampled for this face
        self.geom_hist = collections.deque(maxlen=120)
        self.trail = collections.deque(maxlen=60)       # (t, dist, angle) for the decision map
        self.angle = self.dist = self.dist_depth = self.dist_geom = None
        self.pf = self.pc = None
        self.raw_probs = self.probs = None
        self.cls = None
        self.cls_since = now
        self.announced = False          # "new face" event sent
        self.speed = None               # sideways speed, face widths per second (None = not measured yet)
        self.pos_hist = collections.deque(maxlen=90)   # (t, centre x, width) for the speed
        self.radial = None              # toward/away speed, m/s (None = not measured yet)
        self.approaching = False        # that movement is toward the robot
        self.still_since = None         # when the speed last dropped below WALKBY_STILL_SPEED
        self.moving_since = None        # when a standing person's speed went over a limit
        self.settled = False            # standing still long enough to be allowed to become active
        self.dropout = False            # vanished in place while active: held for FACE_MEMORY_SEC
        self.challenger = None          # index of the class trying to take over
        self.challenge_t = 0.0          # accumulated seconds it has been clearly ahead
        self.required = SWITCH_UP_SEC
        self.mouth_hist = collections.deque(maxlen=300)
        self.lips = None
        self.talk = None
        self.p_talk = 0.0
        self.talking = False
        self.talk_low_since = None
        self.eye_contact = False
        self.ec_pending = 0.0           # seconds the raw eye-contact reading has disagreed
        self.head = None                # head direction + line to camera (degrees), from solvePnP
        self.eye_hist = collections.deque(maxlen=60)
        self.eyes = None                # latest eye landmarks (for drawing)
        self.gaze = None                # (yaw, pitch) where the person looks, degrees
        self.gaze_delta = None          # gaze minus line-to-camera before calibration
        self.gaze_dev = None            # degrees between where they look and the camera
        self.gaze_src = "-"

    def hidden_for(self, now):
        return 0.0 if self.visible else now - self.last_seen


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter + 1e-9)


def center_dist(a, b):
    """Centre distance in units of face width, plus size similarity (0..1)."""
    d = math.hypot((a[0] + a[2] / 2) - (b[0] + b[2] / 2), (a[1] + a[3] / 2) - (b[1] + b[3] / 2))
    size = min(a[2] * a[3], b[2] * b[3]) / max(a[2] * a[3], b[2] * b[3], 1e-9)
    return d / max(a[2], a[3], 1.0), size


def match_score(track_box, det_box):
    d, size = center_dist(track_box, det_box)
    if size < MATCH_MIN_SIZE_RATIO:          # e.g. a far-away person standing where a near one was
        return 0.0
    return iou(track_box, det_box) + 0.5 * max(0.0, 1.0 - d) * size


# ---------------------------------------------------------------------
# The whole system
# ---------------------------------------------------------------------
class AttentionSystem:
    def __init__(self, start_depth=True):
        self.tracks = []
        self.events = collections.deque(maxlen=12)      # (time, id, old, new)
        self.listeners = [self._print_event]
        self.depth = DepthWorker()
        if start_depth:
            self.depth.start()
        self.mouth = MouthAnalyzer()
        self.depth_state = (None, 0.0, 0.0, self.depth.status)
        self.frame_size = (1, 1)
        self.cal = (0.0, 0.0)           # eye-contact calibration offset (yaw, pitch), degrees
        self.pan_px = 0.0               # how far the head has turned, in picture pixels (set every frame by the
        self._last_pan_px = 0.0         # vision loop): a turning head moves the whole picture, so it must not
                                        # look like the people in it are walking sideways

    # ----- events -----
    @staticmethod
    def _print_event(tid, old, new, now):
        print(f"[attention] #{tid}: {old or 'new face'} -> {new or 'gone'}")

    def _emit(self, tid, old, new, now):
        self.events.append((now, tid, old, new))
        for cb in self.listeners:
            try:
                cb(tid, old, new, now)
            except Exception as e:
                print("[attention] listener error:", e)

    def reset(self, now=None):
        now = time.time() if now is None else now
        for tr in self.tracks:
            if tr.announced:
                self._emit(tr.id, tr.cls, None, now)
        self.tracks = []

    def stop(self):
        self.depth.running = False

    def main_track(self):
        vis = [t for t in self.tracks if t.visible and t.confirmed]
        return max(vis, key=lambda t: t.box[2] * t.box[3]) if vis else None

    # ----- per frame -----
    def update(self, frame, faces, now, dt):
        fh, fw = frame.shape[:2]
        self.frame_size = (fw, fh)
        self.depth.submit(frame, now)
        self.depth_state = self.depth.get()
        shift, self._last_pan_px = self.pan_px - self._last_pan_px, self.pan_px
        if shift:                                   # the head turned: where each face was moves in the picture
            for tr in self.tracks:
                tr.box = (tr.box[0] - shift, tr.box[1], tr.box[2], tr.box[3])
        self._associate([] if faces is None else list(faces), now, fw, fh)
        for tr in self.tracks:
            self._update_track(tr, frame, self.depth_state[0], now, dt)

    def _associate(self, dets, now, fw, fh):
        used_t, used_d = set(), set()

        def take(ti, di):
            used_t.add(ti)
            used_d.add(di)
            tr = self.tracks[ti]
            if not tr.visible and now - tr.last_seen > 0.4:
                tr.pose_est.reset()                 # pose guess is stale after a gap
            nb = tuple(float(v) for v in dets[di][:4])
            gap = now - tr.last_seen
            if not tr.visible or gap > 0.5:
                tr.pos_hist.clear()                 # don't measure speed across a gap
            cx = nb[0] + nb[2] / 2 + self.pan_px      # + head turn: position in the room, not in the picture
            tr.pos_hist.append((now, cx, nb[2]))
            keep = max(WALKBY_WINDOW_SEC, WALKBY_RADIAL_WINDOW_SEC)
            while len(tr.pos_hist) > 2 and now - tr.pos_hist[1][0] >= keep:
                tr.pos_hist.popleft()
            hist = list(tr.pos_hist)
            lat = [q for q in hist if now - q[0] <= WALKBY_WINDOW_SEC]
            if now - lat[0][0] >= 0.2:              # sideways: net movement over the window
                w = float(np.median([q[2] for q in lat]))
                tr.speed = abs(cx - lat[0][1]) / max(w, 1.0) / (now - lat[0][0])
            rad = [q for q in hist if now - q[0] <= WALKBY_RADIAL_WINDOW_SEC]
            if len(rad) >= 5 and rad[-1][0] - rad[0][0] >= 0.3:
                # toward/away: trend of log(face width) over the window (line fit), in m/s
                tt = np.array([q[0] for q in rad])
                lw = np.log(np.maximum([q[2] for q in rad], 1.0))
                slope = float(np.polyfit(tt - tt.mean(), lw, 1)[0])
                tr.radial = abs(slope) * (tr.dist or 2.0)
                tr.approaching = slope > 0          # face getting bigger = coming closer
            tr.row, tr.box = dets[di], nb
            tr.box_hist.append((now, nb))
            tr.last_seen, tr.visible, tr.dropout = now, True, False
            tr.hits += 1
            if not tr.confirmed and tr.hits >= TENTATIVE_FRAMES:
                tr.confirmed = True

        # pass 1: overlap / proximity (normal frame-to-frame continuation)
        pairs = sorted(((match_score(t.box, tuple(d[:4])), ti, di)
                        for ti, t in enumerate(self.tracks) for di, d in enumerate(dets)), reverse=True)
        for score, ti, di in pairs:
            if score >= MATCH_MIN_SCORE and ti not in used_t and di not in used_d:
                take(ti, di)
        # pass 2: re-link faces that moved a lot (while hidden, or a detector jump)
        pairs = []
        for ti, t in enumerate(self.tracks):
            if ti in used_t or not t.confirmed:
                continue
            for di, d in enumerate(dets):
                if di in used_d:
                    continue
                dist, size = center_dist(t.box, tuple(d[:4]))
                reach = REACQUIRE_HELD_DIST if t.dropout else REACQUIRE_MAX_DIST
                if dist <= reach and size >= MATCH_MIN_SIZE_RATIO:
                    pairs.append((dist, ti, di))
        for dist, ti, di in sorted(pairs):
            if ti not in used_t and di not in used_d:
                take(ti, di)

        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                if tr.visible:                      # just lost: dropout (hold long) or leaving?
                    x, y, w, h = tr.box
                    at_edge = x < 0.03 * fw or x + w > 0.97 * fw or y < 0.02 * fh or y + h > 0.98 * fh
                    tr.dropout = (tr.confirmed and tr.cls == "active" and not at_edge
                                  and tr.still_since is not None          # not walking
                                  and tr.angle is not None and tr.angle <= 35.0)   # still facing it
                tr.visible = False
        # drop expired tracks (tentative ones immediately) -> their IDs become free again
        keep = []
        for tr in self.tracks:
            hold = FACE_MEMORY_SEC if tr.dropout else TRACK_TIMEOUT_SEC
            expired = (not tr.confirmed and not tr.visible) or now - tr.last_seen > hold
            if expired:
                if tr.announced:
                    self._emit(tr.id, tr.cls, None, now)
            else:
                keep.append(tr)
        self.tracks = keep
        for di, d in enumerate(dets):
            if di not in used_d:
                used = {t.id for t in self.tracks}
                tid = 1
                while tid in used:
                    tid += 1
                self.tracks.append(Track(tid, d, now, fw, fh))
                self.tracks[-1].box_hist.append((now, self.tracks[-1].box))
        self.tracks.sort(key=lambda t: t.id)

    def _update_track(self, tr, frame, depth, now, dt):
        if not tr.visible:                          # hidden: hold everything
            tr.lips = None
            return
        pose = tr.pose_est.estimate(tr.row, dt)
        if pose:
            tr.head = pose
            tr.angle_hist.append((now, pose["angle"]))
            tr.geom_hist.append((now, pose["geom_m"]))
        depth_t = self.depth_state[1]
        if depth is not None and depth_t != tr.depth_frame_t:
            # a new depth map: read it where the face was when that frame was captured (the face
            # has moved since; the current box can land on the wall behind it)
            tr.depth_frame_t = depth_t
            box = box_at(tr, depth_t)
            dd = face_depth(depth, box) if box is not None else None
            if dd is not None and dd > 0.05:
                tr.depth_hist.append((now, dd))
        tr.angle = windowed_median(tr.angle_hist, now, ANGLE_MEDIAN_SEC)
        recent = [v for t, v in tr.depth_hist if now - t <= DEPTH_MAX_AGE_SEC][-DEPTH_MEDIAN_COUNT:]
        tr.dist_depth = float(np.median(recent)) if recent else None
        tr.dist_geom = windowed_median(tr.geom_hist, now, DIST_MEDIAN_SEC)
        if DISTANCE_SOURCE == "geometry" or tr.dist_depth is None:
            tr.dist = tr.dist_geom
        elif DISTANCE_SOURCE == "average" and tr.dist_geom is not None:
            tr.dist = 0.5 * (tr.dist_depth + tr.dist_geom)
        else:
            tr.dist = tr.dist_depth

        if tr.angle is not None and tr.dist is not None:
            tr.pf, tr.pc, tr.raw_probs = classify(tr.angle, tr.dist)
            warm = now - tr.created < WARMUP_SEC
            tau = PROB_TAU_SEC * (0.25 if warm else 1.0)
            tr.probs = tr.raw_probs.copy() if tr.probs is None else \
                tr.probs + ema_alpha(dt, tau) * (tr.raw_probs - tr.probs)
            tr.trail.append((now, tr.dist, tr.angle))
            self._decide(tr, now, dt)

        res = self.mouth.measure(frame, tr.box)
        ratio, tr.lips = res[0], res[1]
        tr.eyes = res[2] if len(res) > 2 else None
        if tr.eyes is not None:
            tr.eye_hist.append((now, tr.eyes["off"]))
        self._gaze(tr, now, dt)

        if ratio is not None:
            tr.mouth_hist.append((now, ratio))
        tr.talk = talk_features(tr.mouth_hist, now)
        target = tr.talk["p"] if tr.talk else 0.0
        if tr.cls != "active":                   # only active people can be talking
            target = 0.0
        tr.p_talk += ema_alpha(dt, TALK_TAU_SEC) * (target - tr.p_talk)
        if tr.cls != "active":
            tr.talking, tr.talk_low_since = False, None
        elif not tr.talking:
            if tr.p_talk >= TALK_ON:
                tr.talking, tr.talk_low_since = True, None
        elif tr.p_talk < TALK_OFF:
            tr.talk_low_since = tr.talk_low_since or now
            if now - tr.talk_low_since >= TALK_HOLD_SEC:
                tr.talking = False
        else:
            tr.talk_low_since = None

    def _gaze(self, tr, now, dt):
        """Eye contact = head direction + iris position points at the camera (separate from the class)."""
        if tr.head is None:
            return
        h = tr.head
        recent = [o for t, o in tr.eye_hist if now - t <= EYE_MEDIAN_SEC]
        if recent:
            ox, oy = np.median(np.array(recent), axis=0)
            eye_yaw = math.degrees(math.asin(float(np.clip(ox / EYE_RADIUS_RATIO, -1, 1))))
            eye_pitch = EYE_PITCH_WEIGHT * math.degrees(math.asin(float(np.clip(oy / EYE_RADIUS_RATIO, -1, 1))))
            tr.gaze_src = "eyes"
        else:
            eye_yaw = eye_pitch = 0.0
            tr.gaze_src = "head"                       # eyes too small / closed: head direction only
        gy, gp = h["head_yaw"] + eye_yaw, h["head_pitch"] + eye_pitch
        tr.gaze = (gy, gp)
        tr.gaze_delta = (gy - h["ray_yaw"], gp - h["ray_pitch"])
        tr.gaze_dev = math.hypot(tr.gaze_delta[0] - self.cal[0], tr.gaze_delta[1] - self.cal[1])
        raw_ec = tr.gaze_dev < EYE_CONTACT_MAX_DEG
        tr.ec_pending = tr.ec_pending + dt if raw_ec != tr.eye_contact else 0.0
        if tr.ec_pending >= (CONTACT_GAINED_DELAY if raw_ec else CONTACT_LOST_DELAY):
            tr.eye_contact, tr.ec_pending = raw_ec, 0.0

    def calibrate(self):
        """Treat where the main person is looking right now as 'at the robot' (C key)."""
        tr = self.main_track()
        if tr is not None and tr.gaze_delta is not None:
            self.cal = tr.gaze_delta
            print(f"[attention] eye contact calibrated: offset yaw {self.cal[0]:+.1f}, pitch {self.cal[1]:+.1f} deg")

    def _decide(self, tr, now, dt):
        best = int(np.argmax(tr.probs))
        if tr.cls is None:                          # first measurement: take it straight away,
            first = CLASSES[best]                   # except "active", which always has to be earned
            tr.cls, tr.cls_since = ("interested" if first == "active" else first), now
        if tr.confirmed and not tr.announced:
            tr.announced = True
            self._emit(tr.id, None, tr.cls, now)
        cur = CLASSES.index(tr.cls)
        margin = float(tr.probs[best] - tr.probs[cur])
        # walk-by check: must have slowed to (nearly) standing still, and stayed that way
        # toward/away movement counts, except coming straight up to the robot once fairly close
        near = (tr.dist or 99) <= ACTIVE_APPROACH_M
        radial = 0.0 if tr.radial is None or (tr.approaching and near) else tr.radial
        unknown = tr.speed is None or (tr.radial is None and not near)   # far: wait for the reading
        over = unknown or tr.speed > WALKBY_STILL_SPEED or radial > WALKBY_RADIAL_SPEED
        clearly = over and (unknown or tr.speed > 2 * WALKBY_STILL_SPEED
                            or radial > 2 * WALKBY_RADIAL_SPEED)     # walking pace, not noise
        if not over:
            tr.moving_since = None
            if tr.still_since is None:
                tr.still_since = now
        elif tr.still_since is not None:                  # standing: ignore short noisy spikes
            tr.moving_since = tr.moving_since or now
            if clearly or now - tr.moving_since >= WALKBY_MOVING_SEC:
                tr.still_since = tr.moving_since = None
        tr.settled = tr.still_since is not None and now - tr.still_since >= WALKBY_SETTLE_SEC
        walking_by = CLASSES[best] == "active" and tr.still_since is None
        if walking_by and tr.challenger is not None and CLASSES[tr.challenger] == "active":
            tr.challenger, tr.challenge_t = None, 0.0     # walking: start over once they stop
        if best != cur and margin >= SWITCH_MARGIN and not walking_by:
            if tr.challenger != best:
                tr.challenger, tr.challenge_t = best, 0.0
            tr.challenge_t += dt
        else:
            # leaky: brief returns drain the timer instead of resetting it
            tr.challenge_t = max(0.0, tr.challenge_t - dt)
            if tr.challenge_t == 0.0:
                tr.challenger = None
        if tr.challenger is None:
            return
        if CLASSES[tr.challenger] == "active":
            # scaled by the position on the decision map: off-axis or farther away = longer
            ang = min(1.0, (tr.angle or 0.0) / FACING_MAX_DEG)
            far = min(1.0, (tr.dist or CLOSE_MAX_M) / CLOSE_MAX_M)
            looking = tr.eye_contact or (tr.angle is not None and tr.angle <= ACTIVE_QUICK_DEG)
            if looking:          # stopped and looking at the robot: quick
                tr.required = ACTIVE_QUICK_SEC * (1.0 + ACTIVE_QUICK_FAR_EXTRA * far)
            else:
                tr.required = ACTIVE_ENTER_SEC * (1.0 + ACTIVE_OFFAXIS_EXTRA * ang + ACTIVE_FAR_EXTRA * far)
        elif tr.challenger < cur and CLASSES[cur] == "active":
            # active is sticky (even right after it appeared): only walking clearly out of range
            # (or leaving the picture, which ends the track) takes it away
            walked_away = tr.dist is not None and tr.dist > CLOSE_MAX_M + ACTIVE_FAR_MARGIN_M
            tr.required = ACTIVE_WALKAWAY_SEC if walked_away else ACTIVE_LOOKAWAY_SEC
        elif now - tr.created < WARMUP_SEC:
            tr.required = WARMUP_SWITCH_SEC
        else:
            strength = min(1.0, max(0.0, (margin - SWITCH_MARGIN) / max(1e-6, 0.8 - SWITCH_MARGIN)))
            if tr.challenger < cur:
                tr.required = SWITCH_DOWN_SEC * (1.0 - STRONG_SPEEDUP * strength)
            else:
                tr.required = SWITCH_UP_SEC * (1.0 - STRONG_SPEEDUP * strength)
        if tr.challenge_t >= tr.required and (tr.settled or CLASSES[tr.challenger] != "active"):
            old = tr.cls
            tr.cls, tr.cls_since = CLASSES[tr.challenger], now
            tr.challenger, tr.challenge_t = None, 0.0
            if tr.announced:
                self._emit(tr.id, old, tr.cls, now)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def draw_overlay(self, img, s, now):
        """Brackets, labels, facing arrow and lip line on the camera image (scale s)."""
        for tr in self.tracks:
            if not tr.confirmed:
                continue
            color = CLASS_COLORS.get(tr.cls, (200, 200, 200))
            x, y, w, h = [v * s for v in tr.box]
            pad = 6
            x0, y0, x1, y1 = int(x - pad), int(y - pad), int(x + w + pad), int(y + h + pad)
            L = max(8, int(min(x1 - x0, y1 - y0) * 0.22))
            th = 2 if tr.visible else 1
            for (cx, cy, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
                cv2.line(img, (cx, cy), (cx + dx * L, cy), color, th, cv2.LINE_AA)
                cv2.line(img, (cx, cy), (cx, cy + dy * L), color, th, cv2.LINE_AA)
            if tr.cls is not None and tr.probs is not None:
                tag = f"#{tr.id} {tr.cls.upper()} {tr.probs[CLASSES.index(tr.cls)] * 100:.0f}%"
                if tr.visible and tr.eye_contact:
                    tag += "  EYE CONTACT"
            else:
                tag = f"#{tr.id} measuring"
            ty = y0 - 8
            label(img, tag, (x0, ty), (0, 0, 0), 0.5, bg=color)
            if tr.talking:
                label(img, "TALKING", (x0, ty - 22), (0, 0, 0), 0.45, bg=TALK_COLOR)
            if tr.challenger is not None:
                label(img, f"-> {CLASSES[tr.challenger]} {tr.challenge_t:.1f}/{tr.required:.1f}s",
                      (x0, y1 + 16), (230, 230, 230), 0.42)
            if not tr.visible:
                if tr.dropout:
                    label(img, f"lost in place {tr.hidden_for(now):.1f}/{FACE_MEMORY_SEC:.0f}s (same person if back)",
                          (x0, y1 + 32), color, 0.42)
                else:
                    label(img, f"hidden {tr.hidden_for(now):.1f}/{TRACK_TIMEOUT_SEC:.1f}s (holding)",
                          (x0, y1 + 32), color, 0.42)
                continue
            if tr.still_since is None and tr.speed is not None:
                label(img, f"moving {tr.speed:.1f} w/s, {tr.radial or 0:.1f} m/s (can't become active)", (x0, y1 + 32),
                      (120, 200, 255), 0.42)
            if tr.pose_est.rvec is not None:
                o, tip = tr.pose_est.project([[0, 0, 0], [0, 0, -110.0]])
                cv2.arrowedLine(img, tuple(np.round(o * s).astype(int)), tuple(np.round(tip * s).astype(int)),
                                (255, 120, 0), 2, cv2.LINE_AA, tipLength=0.18)
            if tr.eyes is not None:
                for a, b, c in tr.eyes["pts"]:
                    cv2.line(img, tuple(np.round(a * s).astype(int)), tuple(np.round(b * s).astype(int)),
                             (200, 200, 200), 1, cv2.LINE_AA)
                    cv2.circle(img, tuple(np.round(c * s).astype(int)), max(2, int(2 * s + 1)), (0, 0, 255), -1, cv2.LINE_AA)
            if tr.gaze is not None and tr.gaze_dev is not None:
                ex, ey = (x + w / 2), (y + 0.4 * h)
                L = 0.9 * w
                gx = ex + L * math.sin(math.radians(tr.gaze[0] - self.cal[0]))
                gy = ey + L * math.sin(math.radians(tr.gaze[1] - self.cal[1]))
                col = (60, 220, 60) if tr.eye_contact else (0, 140, 255)
                cv2.arrowedLine(img, (int(ex), int(ey)), (int(gx), int(gy)), col, 2, cv2.LINE_AA, tipLength=0.25)
                label(img, f"gaze {tr.gaze_dev:.0f}deg off ({tr.gaze_src})", (x0, y1 + 48), col, 0.42)
            if tr.lips is not None:
                up, lo, le, ri = [np.round(p * s).astype(int) for p in tr.lips]
                cv2.line(img, tuple(le), tuple(ri), TALK_COLOR, 1, cv2.LINE_AA)
                cv2.line(img, tuple(up), tuple(lo), TALK_COLOR, 2, cv2.LINE_AA)

    def draw_panel(self, w, h, now):
        img = np.full((h, w, 3), 24, np.uint8)
        vis = [t for t in self.tracks if t.confirmed]
        n_vis = sum(t.visible for t in vis)
        depth, depth_t, ms, status = self.depth_state
        dtxt = status if depth is None else f"{ms:.0f} ms, {1000 * (time.time() - depth_t):.0f} ms old"
        talkers = [f"#{t.id}" for t in vis if t.talking]
        ttxt = "nobody" if not talkers else (talkers[0] if len(talkers) == 1 else
                                             ", ".join(talkers[:-1]) + f" and {talkers[-1]}")
        label(img, f"ATTENTION   faces: {n_vis} visible, {len(vis) - n_vis} held", (8, 17), (255, 255, 255), 0.48)
        label(img, f"Talking: {ttxt}", (int(w * 0.42), 17), TALK_COLOR if talkers else (170, 170, 170), 0.48)
        label(img, f"depth: {dtxt}   lips: {self.mouth.status}", (int(w * 0.66), 17), (150, 150, 150), 0.38)
        top, pad = 26, 8
        bh = h - top - pad
        if bh < 60:
            return img
        c1 = int(w * 0.26)
        c2 = int(w * 0.27)
        c3 = w - c1 - c2 - 4 * pad
        self._draw_depth(img, pad, top, c1, bh, depth, vis)
        self._draw_decision(img, 2 * pad + c1, top, c2, bh, vis, now)
        self._draw_table(img, 3 * pad + c1 + c2, top, c3, bh, vis, now)
        return img

    def _draw_depth(self, img, x, y, w, h, depth, tracks):
        fw, fh = self.frame_size
        avail = h - 30
        dw, dh = w, int(w * fh / fw)
        if dh > avail:
            dh, dw = avail, int(avail * fw / fh)
        if depth is None:
            cv2.rectangle(img, (x, y), (x + dw, y + dh), (48, 48, 48), -1)
            label(img, "depth: " + ("starting..." if "unavailable" not in self.depth_state[3] else "unavailable"),
                  (x + 6, y + dh // 2), (190, 190, 190), 0.42)
        else:
            norm = np.clip(1.0 - depth / DEPTH_MAX_M, 0, 1)
            heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            img[y:y + dh, x:x + dw] = cv2.resize(heat, (dw, dh), interpolation=cv2.INTER_AREA)
            sx, sy = dw / fw, dh / fh
            depth_t = self.depth_state[1]
            for tr in tracks:
                bx, by, bw, bh = box_at(tr, depth_t) or tr.box     # where it was in this snapshot
                c = CLASS_COLORS.get(tr.cls, (255, 255, 255))
                q0 = (int(x + bx * sx), int(y + by * sy))
                q1 = (int(x + (bx + bw) * sx), int(y + (by + bh) * sy))
                cv2.rectangle(img, q0, q1, (255, 255, 255), 2)
                cv2.rectangle(img, q0, q1, c, 1)
                if tr.dist_depth is not None:
                    label(img, f"#{tr.id} {tr.dist_depth:.1f}m", (q0[0], max(y + 10, q0[1] - 3)), (255, 255, 255), 0.38)
        cb = y + dh + 4
        grad = np.linspace(1, 0, dw)[None, :].repeat(7, 0)
        img[cb:cb + 7, x:x + dw] = cv2.applyColorMap((grad * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        step = max(1, int(math.ceil(DEPTH_MAX_M / 5)))
        for m in range(0, int(DEPTH_MAX_M) + 1, step):
            xx = x + int(dw * m / DEPTH_MAX_M)
            label(img, f"{m}m", (min(xx, x + dw - 20), cb + 20), (190, 190, 190), 0.35)

    def _draw_decision(self, img, x, y, w, h, tracks, now):
        label(img, "distance vs facing angle", (x, y + 11), (220, 220, 220), 0.4)
        ax0, ay0, ax1, ay1 = x + 24, y + 18, x + w - 4, y + h - 16
        if ax1 - ax0 < 40 or ay1 - ay0 < 30:
            return
        X = lambda d: int(ax0 + (ax1 - ax0) * min(max(d, 0), DECISION_MAP_MAX_M) / DECISION_MAP_MAX_M)
        Y = lambda a: int(ay0 + (ay1 - ay0) * min(max(a, 0), 90.0) / 90.0)
        xc, yc = X(CLOSE_MAX_M), Y(FACING_MAX_DEG)
        dim = lambda c: tuple(int(v * 0.35) for v in c)
        cv2.rectangle(img, (ax0, ay0), (xc, yc), dim(CLASS_COLORS["active"]), -1)
        cv2.rectangle(img, (xc, ay0), (ax1, yc), dim(CLASS_COLORS["interested"]), -1)
        cv2.rectangle(img, (ax0, yc), (xc, ay1), dim(CLASS_COLORS["interested"]), -1)
        cv2.rectangle(img, (xc, yc), (ax1, ay1), dim(CLASS_COLORS["uninterested"]), -1)
        for xx in (X(CLOSE_MAX_M - 2 * CLOSE_SOFT_M), X(CLOSE_MAX_M + 2 * CLOSE_SOFT_M)):
            cv2.line(img, (xx, ay0), (xx, ay1), (110, 110, 110), 1)
        for yy in (Y(FACING_MAX_DEG - 2 * FACING_SOFT_DEG), Y(FACING_MAX_DEG + 2 * FACING_SOFT_DEG)):
            cv2.line(img, (ax0, yy), (ax1, yy), (110, 110, 110), 1)
        cv2.line(img, (xc, ay0), (xc, ay1), (230, 230, 230), 1)
        cv2.line(img, (ax0, yc), (ax1, yc), (230, 230, 230), 1)
        label(img, "ACTIVE", (ax0 + 3, ay0 + 12), CLASS_COLORS["active"], 0.36)
        label(img, "INTERESTED", (xc + 3, ay0 + 12), CLASS_COLORS["interested"], 0.36)
        label(img, "UNINTERESTED", (xc + 3, ay1 - 4), CLASS_COLORS["uninterested"], 0.36)
        for a in (0, 45, 90):
            label(img, f"{a}", (x, Y(a) + 4), (170, 170, 170), 0.33)
        step = max(1, int(math.ceil(DECISION_MAP_MAX_M / 5)))
        for m in range(0, int(DECISION_MAP_MAX_M) + 1, step):
            label(img, f"{m}m", (min(X(m), ax1 - 18), ay1 + 12), (170, 170, 170), 0.33)
        for tr in tracks:
            c = CLASS_COLORS.get(tr.cls, (255, 255, 255))
            pts = [(X(d), Y(a)) for t, d, a in tr.trail if now - t <= 3.0]
            for p0, p1 in zip(pts, pts[1:]):
                cv2.line(img, p0, p1, tuple(int(v * 0.7) for v in c), 1, cv2.LINE_AA)
            if tr.angle is None or tr.dist is None:
                continue
            pt = (X(tr.dist), Y(tr.angle))
            cv2.circle(img, pt, 5, c, -1 if tr.visible else 1, cv2.LINE_AA)
            cv2.circle(img, pt, 5, (255, 255, 255), 1, cv2.LINE_AA)
            label(img, f"#{tr.id}", (pt[0] + 7, pt[1] - 4), (255, 255, 255), 0.38)

    def _draw_table(self, img, x, y, w, h, tracks, now):
        cols = [0, 28, 140, 236, 284, 336]
        heads = ["ID", "class", "pending change", "face", "dist", "talking"]
        for c, t in zip(cols, heads):
            if c < w - 20:
                label(img, t, (x + c, y + 11), (160, 160, 160), 0.36)
        row_h = 34
        n_events = min(len(self.events), 4)
        rows_room = max(0, int((h - 18 - n_events * 14 - 18) // row_h))
        yy = y + 18
        for tr in tracks[:rows_room]:
            color = CLASS_COLORS.get(tr.cls, (200, 200, 200))
            label(img, f"#{tr.id}", (x + cols[0], yy + 14), color, 0.5)
            if tr.probs is not None and tr.cls is not None:
                k = CLASSES.index(tr.cls)
                bar(img, x + cols[1], yy + 3, 104, 14, tr.probs[k], color)
                label(img, f"{tr.cls} {tr.probs[k] * 100:.0f}%", (x + cols[1] + 3, yy + 14), (255, 255, 255), 0.36)
                small = "U {:.2f} I {:.2f} A {:.2f}".format(*tr.probs)
                label(img, small, (x + cols[1], yy + 29), (150, 150, 150), 0.32)
            if tr.challenger is not None:
                bar(img, x + cols[2], yy + 3, 88, 14, tr.challenge_t / max(tr.required, 1e-6),
                    CLASS_COLORS[CLASSES[tr.challenger]])
                label(img, f"-> {CLASSES[tr.challenger]}", (x + cols[2] + 3, yy + 14), (255, 255, 255), 0.33)
                label(img, f"{tr.challenge_t:.1f}/{tr.required:.1f}s", (x + cols[2], yy + 29), (150, 150, 150), 0.32)
            else:
                label(img, "stable" if tr.visible else f"hidden {tr.hidden_for(now):.1f}s",
                      (x + cols[2], yy + 14), (130, 130, 130), 0.36)
            if tr.visible:
                label(img, "eye contact" if tr.eye_contact else "no eye contact", (x + cols[2], yy + 29),
                      (120, 220, 120) if tr.eye_contact else (130, 130, 130), 0.32)
            if tr.angle is not None and cols[3] < w - 30:
                label(img, f"{tr.angle:.0f}deg", (x + cols[3], yy + 14), (225, 225, 225), 0.38)
                if tr.pf is not None:
                    label(img, f"p {tr.pf:.2f}", (x + cols[3], yy + 29), (150, 150, 150), 0.32)
            if tr.dist is not None and cols[4] < w - 30:
                label(img, f"{tr.dist:.1f}m", (x + cols[4], yy + 14), (225, 225, 225), 0.38)
                if tr.pc is not None:
                    label(img, f"p {tr.pc:.2f}", (x + cols[4], yy + 29), (150, 150, 150), 0.32)
            if cols[5] < w - 40:
                tw = min(70, w - cols[5] - 2)
                bar(img, x + cols[5], yy + 3, tw, 14, tr.p_talk, TALK_COLOR if tr.talking else (120, 120, 120))
                if tr.talking:
                    label(img, "TALK", (x + cols[5] + 3, yy + 14), (0, 0, 0), 0.36)
                # sparkline of mouth opening
                pts = [(t, r) for t, r in tr.mouth_hist if now - t <= 2.0]
                if len(pts) > 1:
                    poly = np.array([[x + cols[5] + int(tw * (1 - (now - t) / 2.0)),
                                      yy + 32 - int(12 * min(r / 0.3, 1.0))] for t, r in pts], np.int32)
                    cv2.polylines(img, [poly], False, TALK_COLOR if tr.talking else (170, 170, 170), 1, cv2.LINE_AA)
            yy += row_h
        if len(tracks) > rows_room:
            label(img, f"+{len(tracks) - rows_room} more", (x, yy + 10), (150, 150, 150), 0.36)
        # recent class changes (what the robot would react to)
        ey = y + h - n_events * 14 - 4
        label(img, "class changes:", (x, ey), (160, 160, 160), 0.36)
        for i, (t, tid, old, new) in enumerate(list(self.events)[-n_events:]):
            ago = now - t
            txt = f"{ago:5.1f}s ago  #{tid}: {old or 'new'} -> {new or 'gone'}"
            label(img, txt, (x + 6, ey + 14 * (i + 1)), CLASS_COLORS.get(new, (170, 170, 170)), 0.36)


# ---------------------------------------------------------------------
# small drawing helpers
# ---------------------------------------------------------------------
def label(img, text, org, color, scale=0.45, bg=None):
    org = (int(org[0]), int(org[1]))
    if bg is not None:
        (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
        cv2.rectangle(img, (org[0] - 3, org[1] - th - 4), (org[0] + tw + 3, org[1] + base), bg, -1)
        cv2.putText(img, text, org, FONT, scale, color, 1, cv2.LINE_AA)
        return
    if scale >= 0.45:
        outlined_text(img, text, org, FONT, scale, color)
        return
    cv2.putText(img, text, org, FONT, scale, color, 1, cv2.LINE_AA)


def bar(img, x, y, w, h, frac, color, bgc=(58, 58, 58)):
    x, y, w, h = int(x), int(y), int(w), int(h)
    cv2.rectangle(img, (x, y), (x + w, y + h), bgc, -1)
    cv2.rectangle(img, (x, y), (x + int(w * max(0.0, min(1.0, frac))), y + h), color, -1)


# =====================================================================
# Eye contact, gaze timing and the animated eyes
# =====================================================================

def sample(mean_sd, minimum=0.2):
    """Gaussian sample clipped to a minimum (avoids zero/negative durations)."""
    mean, sd = mean_sd
    return max(minimum, random.gauss(mean, sd))


def clip_box(v):
    return np.clip(np.asarray(v, dtype=float), -1.0, 1.0)


def make_dpi_aware():
    """Stop Windows from blurrily upscaling the OpenCV window on high-DPI screens."""
    if os.name != "nt":
        return
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


class OneEuro:
    """One Euro filter (Casiez et al., 2012) for a vector."""

    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None
        self.dx = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x = None

    def __call__(self, x, dt):
        x = np.asarray(x, dtype=float)
        if self.x is None or dt <= 0:
            self.x, self.dx = x.copy(), np.zeros_like(x)
            return self.x
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * (x - self.x) / dt + (1 - a_d) * self.dx
        a = self._alpha(self.min_cutoff + self.beta * np.linalg.norm(self.dx), dt)
        self.x = a * x + (1 - a) * self.x
        return self.x


# ---------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------

class OpenCVCamera:
    def __init__(self):
        # DirectShow opens webcams faster and more reliably on Windows
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(CAMERA_INDEX, backend)
        # MJPG lets most webcams deliver HD; the default (YUY2) often caps at 640x480
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Camera resolution: {w}x{h}")

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        self.cap.release()


class PiCamera:
    """Raspberry Pi camera (e.g. Camera Module 3) through Picamera2/libcamera. On a Pi 5 the
    ribbon-cable camera does not show up as a normal webcam for OpenCV."""

    def __init__(self):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        # "RGB888" in Picamera2 is stored blue-green-red, which is what OpenCV expects
        cfg = self.cam.create_video_configuration(main={"size": tuple(CAMERA_SIZE), "format": "RGB888"},
                                                  buffer_count=4)
        self.cam.configure(cfg)
        self.cam.start()
        try:                                      # Camera Module 3: keep refocusing on people
            from libcamera import controls
            self.cam.set_controls({"AfMode": controls.AfModeEnum.Continuous})
        except Exception:
            pass                                  # camera without autofocus
        print(f"Pi camera resolution: {CAMERA_SIZE[0]}x{CAMERA_SIZE[1]}")

    def read(self):
        try:
            frame = self.cam.capture_array("main")
        except Exception:
            return None
        return frame[:, :, :3] if frame.ndim == 3 and frame.shape[2] == 4 else frame

    def release(self):
        try:
            self.cam.stop()
            self.cam.close()
        except Exception:
            pass


def open_camera():
    """CAMERA_TYPE "auto": the Pi camera if Picamera2 is installed and finds one, else OpenCV."""
    if CAMERA_TYPE in ("auto", "picamera2"):
        try:
            from picamera2 import Picamera2
            if Picamera2.global_camera_info():
                return PiCamera()
            if CAMERA_TYPE == "picamera2":
                raise RuntimeError("Picamera2 found no Raspberry Pi camera (check the ribbon cable)")
        except ImportError:
            if CAMERA_TYPE == "picamera2":
                raise RuntimeError("picamera2 is not installed (sudo apt install python3-picamera2, and "
                                   "make the venv with --system-site-packages)")
    return OpenCVCamera()


# ---------------------------------------------------------------------
# Face detection (YuNet). Eye contact is measured per face in the attention system.
# ---------------------------------------------------------------------

class FaceDetector:
    """YuNet on a downscaled frame; returns every face (frame coordinates) and the main one."""

    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(
            ensure_file(YUNET_FILE, YUNET_URL), "", (DETECT_WIDTH, DETECT_WIDTH),
            SCORE_THRESHOLD, 0.3, 5000)
        self.all_faces = None
        self.pos_filter = OneEuro(SMOOTH_MIN_CUTOFF, SMOOTH_BETA)

    def detect(self, frame, dt):
        """Returns the main (largest) face {box, pos} or None; all faces go to self.all_faces."""
        h, w = frame.shape[:2]
        scale = min(1.0, DETECT_WIDTH / w)
        small = cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))),
                           interpolation=cv2.INTER_AREA) if scale < 1 else frame
        self.detector.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.detector.detect(small)
        if faces is None or len(faces) == 0:
            self.all_faces = None
            self.pos_filter.reset()
            return None
        faces = faces.copy()
        faces[:, :14] /= scale
        self.all_faces = faces
        f = max(faces, key=lambda r: r[2] * r[3])          # largest = closest person
        eye_mid = (f[4:6] + f[6:8]) / 2
        raw = np.array([(eye_mid[0] / w) * 2 - 1, (eye_mid[1] / h) * 2 - 1])
        return {"box": f[0:4], "pos": clip_box(self.pos_filter(raw, dt) * FACE_GAIN)}


# ---------------------------------------------------------------------
# Gaze controller (Andrist et al. 2013 timings)
# ---------------------------------------------------------------------

class GazeController:
    def __init__(self, now):
        self.role = "listening"
        self.mode = "idle"            # idle | look | avert | yield
        self.reason = ""
        self.mode_end = 0.0
        self.avert_target = np.zeros(2)
        self.mutual_time = 0.0
        self.next_between = sample(AVERSION[self.role]["between"])
        self.idle_target = np.zeros(2)
        self.idle_next = now

    def _reset_timer(self):
        self.mutual_time = 0.0
        self.next_between = sample(AVERSION[self.role]["between"])

    def _aversion_direction(self, kind):
        # Always downward (and a bit to the side): looking up or straight sideways reads as
        # looking at someone else.
        spread = 45 if kind == "cognitive" else 55
        angle = random.uniform(-spread, spread)            # 0 = straight down
        d = np.array([math.sin(math.radians(angle)), math.cos(math.radians(angle))])
        return d * random.uniform(0.7, 1.0)

    def _start_aversion(self, now, length, kind, face_pos):
        base = face_pos if face_pos is not None else np.zeros(2)
        self.avert_target = clip_box(base * 0.3 + self._aversion_direction(kind))
        self.mode = "avert"
        self.reason = kind
        self.mode_end = now + length

    def toggle_role(self, now, face_pos):
        if self.mode == "yield":
            return
        if self.role == "listening":
            self.role = "speaking"
            self._reset_timer()
            self._start_aversion(now, sample(TURN_START_LENGTH), "turn start", face_pos)
        else:
            self.mode = "yield"
            self.reason = "turn yield"
            self.mode_end = now + TURN_END_HOLD

    def think(self, now, face_pos):
        if self.mode != "yield":
            self._start_aversion(now, sample(COGNITIVE_LENGTH), "cognitive", face_pos)

    def update(self, now, dt, face_pos, eye_contact, someone_talking=False):
        if someone_talking:
            # never look away from a person who is talking: cancel any glance and pause the timer
            if self.mode == "avert":
                self.mode = "look"
                self._reset_timer()
            eye_contact = False
        if self.mode == "yield":
            if now >= self.mode_end:
                self.role = "listening"
                self.mode = "look"
                self._reset_timer()
            return face_pos if face_pos is not None else np.zeros(2)

        if self.mode == "avert":
            if now < self.mode_end:
                return self.avert_target
            self.mode = "look"
            self._reset_timer()

        if face_pos is None:
            self.mode = "idle"
            self.reason = ""
            if now >= self.idle_next:
                self.idle_target = np.random.uniform(-0.6, 0.6, 2)
                self.idle_next = now + random.uniform(1.5, 4.0)
            return self.idle_target

        self.mode = "look"
        self.reason = ""
        # Intimacy-regulating aversions only build up during mutual gaze;
        # the timer pauses while the user is looking away.
        if eye_contact:
            self.mutual_time += dt
            if self.mutual_time >= self.next_between:
                self._start_aversion(now, sample(AVERSION[self.role]["length"]),
                                     "intimacy", face_pos)
                return self.avert_target
        return face_pos


# ---------------------------------------------------------------------
# Eye style: normal by default, happy when the user glances back
# ---------------------------------------------------------------------

class StyleDirector:
    def __init__(self, now):
        self.name = "normal"
        self.current = dict(STYLES["normal"])
        self.start = dict(self.current)
        self.t0 = now
        self.happy_until = 0.0
        self.last_happy = -1e9
        self.prev_contact = False
        self.manual = None

    def _set(self, name, now):
        if name != self.name:
            self.start = dict(self.current)
            self.name = name
            self.t0 = now

    def update(self, now, contact, force=None):
        if self.manual is not None:
            self._set(self.manual, now)
        elif force is not None:
            self._set(force, now)
        else:
            if contact and not self.prev_contact and now - self.last_happy > HAPPY_COOLDOWN:
                self.happy_until = now + HAPPY_TIME
                self.last_happy = now
            self._set("happy" if now < self.happy_until else "normal", now)
        self.prev_contact = contact

        t = min(1.0, (now - self.t0) / STYLE_MORPH_TIME)
        s = t * t * (3 - 2 * t)                        # smoothstep
        target = STYLES[self.name]
        self.current = {k: self.start[k] + (target[k] - self.start[k]) * s for k in target}
        return self.current


# ---------------------------------------------------------------------
# Eye renderer: white shapes with a black outline, anti-aliased
# ---------------------------------------------------------------------

def build_happy_sprite(w, h, outline, tip_round, ss=4):
    """Happy '^' eye at 4x supersampling: ellipse with a circle carved from below,
    tips rounded by a morphological opening. Returns (outer, white) coverage maps."""
    pad = int(outline + 4)
    W, H = int(2 * (w + pad)), int(2 * (h + pad))
    yy, xx = np.mgrid[0:H * ss, 0:W * ss].astype(np.float32) + 0.5
    xl, yl = xx / ss - W / 2, yy / ss - H / 2
    ell = (xl / w) ** 2 + (yl / h) ** 2 <= 1
    R = max(w, h) * 1.15
    carve = np.hypot(xl, yl - (-0.45 * h + R)) <= R
    shape = ((ell & ~carve) * 255).astype(np.uint8)

    def disk(r):
        r = max(1, int(round(r)))
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    outer = cv2.dilate(shape, disk(outline / 2 * ss))
    outer = cv2.morphologyEx(outer, cv2.MORPH_OPEN, disk(tip_round * ss))
    inner = cv2.erode(outer, disk(outline * ss))
    outer = cv2.resize(outer, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    inner = cv2.resize(inner, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return outer, inner


class EyeRenderer:
    def __init__(self, size, now):
        self.w, self.h = size
        self.pos = np.zeros(2)
        self.vel = np.zeros(2)
        self.last_target = np.zeros(2)
        self.blink_start = -1.0
        self.next_blink = now + random.uniform(*BLINK_INTERVAL)
        hp = STYLES["happy"]
        self.happy_sprite = build_happy_sprite(hp["w"] * self.h, hp["h"] * self.h,
                                               OUTLINE, HAPPY_TIP_ROUND)

    def _blinking(self, now):
        return 0 <= now - self.blink_start < BLINK_DURATION

    def _start_blink(self, now):
        if not self._blinking(now):
            self.blink_start = now
            self.next_blink = now + random.uniform(*BLINK_INTERVAL)

    def openness(self, now):
        if not self._blinking(now):
            return 1.0
        t = (now - self.blink_start) / BLINK_DURATION
        return abs(1 - 2 * t)

    def update(self, now, dt, target):
        target = clip_box(target)
        if np.linalg.norm(target - self.last_target) > 0.6 and \
                random.random() < GAZE_SHIFT_BLINK_CHANCE:
            self._start_blink(now)
        self.last_target = target

        # critically damped spring, sub-stepped for stability
        steps = max(1, int(math.ceil(dt / (1 / 240))))
        h = dt / steps
        k = EYE_SPRING
        for _ in range(steps):
            acc = k * k * (target - self.pos) - 2 * k * self.vel
            self.vel += acc * h
            self.pos += self.vel * h

        if now >= self.next_blink:
            self._start_blink(now)

    @staticmethod
    def _blit_max(dst, src, cx, cy):
        """Max-composite src centred at (cx, cy) into dst, clipped to the screen."""
        sh, sw = src.shape
        x0, y0 = int(round(cx - sw / 2)), int(round(cy - sh / 2))
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(dst.shape[1], x0 + sw), min(dst.shape[0], y0 + sh)
        if dx1 <= dx0 or dy1 <= dy0:
            return
        roi = dst[dy0:dy1, dx0:dx1]
        np.maximum(roi, src[dy0 - y0:dy1 - y0, dx0 - x0:dx1 - x0], out=roi)

    def _draw_happy(self, outer_c, white_c, cx, cy, scale):
        outer, inner = self.happy_sprite
        size = (max(1, int(round(outer.shape[1] * scale))),
                max(1, int(round(outer.shape[0] * scale))))
        self._blit_max(outer_c, cv2.resize(outer, size, interpolation=cv2.INTER_LINEAR), cx, cy)
        self._blit_max(white_c, cv2.resize(inner, size, interpolation=cv2.INTER_LINEAR), cx, cy)

    def _draw_eye(self, outer_c, white_c, cx, cy, w, h, p, open_, gaze):
        m = OUTLINE / 2 + 3
        x0, x1 = max(0, int(cx - w - m)), min(self.w, int(cx + w + m + 1))
        y0, y1 = max(0, int(cy - h - m)), min(self.h, int(cy + h + m + 1))
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        xl, yl = xx + 0.5 - cx, yy + 0.5 - cy

        # rounded box (normal), blended toward an ellipse (happy) so the top stays curved
        rr = max(0.5, p["r"] * min(w, h))
        qx, qy = np.abs(xl) - (w - rr), np.abs(yl) - (h - rr)
        d = (np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
             + np.minimum(np.maximum(qx, qy), 0) - rr)
        if p["happy"] > 0.001:
            k0 = np.hypot(xl / w, yl / h)
            k1 = np.maximum(np.hypot(xl / w ** 2, yl / h ** 2), 1e-6)
            d = d + (k0 * (k0 - 1) / k1 - d) * p["happy"]
            R = max(w, h) * 1.15
            carve_top = h * 1.02 + (-0.45 * h - h * 1.02) * p["happy"]
            d = np.maximum(d, R - np.hypot(xl, yl - (carve_top + R)))

        # blink: lids meet in the middle (only while blinking, so nothing is cropped)
        if open_ < 1.0:
            d = np.maximum(d, np.maximum(-h * open_ - yl, yl - h * open_))

        outer = np.clip(0.5 - (d - OUTLINE / 2), 0, 1)
        white = np.clip(0.5 - (d + OUTLINE / 2), 0, 1)

        # solid black pupil pointing toward the gaze target
        if p["pupil"] > 0.01:
            pr = p["pupil"] * w
            room_x, room_y = max(0.0, w - pr) * 0.85, max(0.0, h - pr) * 0.85
            gn = np.linalg.norm(gaze)
            gp = gaze / gn if gn > 1 else gaze          # stay inside the rounded shape
            pd = np.hypot(xl - gp[0] * room_x, yl - gp[1] * room_y) - pr
            white *= np.clip(0.5 + pd, 0, 1)

        for canvas, cov in ((outer_c, outer), (white_c, white)):
            roi = canvas[y0:y1, x0:x1]
            np.maximum(roi, cov, out=roi)

    def draw(self, now, p):
        outer_c = np.zeros((self.h, self.w), np.float32)
        white_c = np.zeros((self.h, self.w), np.float32)
        g = self.pos
        fully_happy = p["happy"] > 0.999
        open_ = 1.0 if fully_happy else self.openness(now)   # no blink on closed arches
        sep = self.w * 0.19 * (1 - 0.08 * abs(g[0]))   # slight perspective squeeze
        gx = self.w / 2 + g[0] * self.w * EYE_TRAVEL[0]
        gy = self.h / 2 + g[1] * self.h * EYE_TRAVEL[1]

        scales = [1 + 0.10 * g[0] * side for side in (-1, 1)]  # gaze-side eye looks closer
        max_w = p["w"] * self.h * max(scales) + OUTLINE / 2
        max_h = p["h"] * self.h * max(scales) + OUTLINE / 2
        gx = float(np.clip(gx, sep + max_w + 4, self.w - sep - max_w - 4))
        gy = float(np.clip(gy, max_h + 4, self.h - max_h - 4))

        for side, s in zip((-1, 1), scales):
            cx = gx + side * sep
            if fully_happy:
                self._draw_happy(outer_c, white_c, cx, gy, s)
            else:
                self._draw_eye(outer_c, white_c, cx, gy, p["w"] * self.h * s,
                               p["h"] * self.h * s, p, open_, g)

        img = white_c * 255 + (1 - outer_c) * BACKGROUND
        return cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------------
# Camera panel overlay
# ---------------------------------------------------------------------

def outlined_text(img, text, org, font, scale, color, thick=1):
    """Text with a black outline. The outline is the same-thickness text shifted 1 px each way:
    a thicker Hershey stroke also widens every letter's advance, so a thick outline drifts away
    from the text and looks doubled."""
    x, y = int(org[0]), int(org[1])
    for dx, dy in ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)):
        cv2.putText(img, text, (x + dx, y + dy), font, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, color, thick, cv2.LINE_AA)


def put_text(img, text, org, color=(255, 255, 255), scale=0.5):
    outlined_text(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color)


def fit_into(img, size, bg=0):
    """Scale img to fit inside size=(w, h) keeping its aspect ratio, centred on a background."""
    w, h = size
    s = min(w / img.shape[1], h / img.shape[0])
    out_w, out_h = max(1, int(round(img.shape[1] * s))), max(1, int(round(img.shape[0] * s)))
    canvas = np.full((h, w, 3), bg, np.uint8)
    x0, y0 = (w - out_w) // 2, (h - out_h) // 2
    canvas[y0:y0 + out_h, x0:x0 + out_w] = cv2.resize(
        img, (out_w, out_h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return canvas


def draw_camera_panel(frame, gaze, style, contact, now, size, attention):
    """Camera view with the attention overlay (classes, gaze arrows, lips) and robot gaze state."""
    s = min(size[0] / frame.shape[1], size[1] / frame.shape[0])
    panel = cv2.resize(frame, (int(round(frame.shape[1] * s)), int(round(frame.shape[0] * s))),
                       interpolation=cv2.INTER_AREA)
    attention.draw_overlay(panel, s, time.time())
    main = attention.main_track()
    if main is None:
        put_text(panel, "no face", (10, 24), (180, 180, 180), 0.6)
    else:
        txt = "EYE CONTACT" if contact else "no eye contact"
        if main.gaze_dev is not None:
            txt += f"  (gaze {main.gaze_dev:.0f} deg off, {main.gaze_src})"
        put_text(panel, txt, (10, 24), (0, 220, 0) if contact else (0, 140, 255), 0.6)
    lines = [f"robot: {gaze.role.upper()}",
             f"gaze mode: {gaze.mode}" + (f" ({gaze.reason})" if gaze.reason else "")]
    if gaze.mode in ("avert", "yield"):
        lines.append(f"  ends in {max(0.0, gaze.mode_end - now):.1f} s")
    else:
        lines.append(f"eye contact {gaze.mutual_time:.1f} / {gaze.next_between:.1f} s before glancing down")
    lines.append(f"eye style: {style.name}" + (" (manual)" if style.manual else ""))
    y0 = panel.shape[0] - 20 * len(lines) - 6
    for i, line in enumerate(lines):
        put_text(panel, line, (10, y0 + 20 * i + 14))
    return fit_into(panel, size)


# =====================================================================
# Robot screen: eyes on a white panel, subtitles, volume buttons
# =====================================================================

class _Volume:
    value = VOLUME_START


VOLUME = _Volume()               # replaced in main() by a value shared with the audio process


def volume_gain(level):
    """On-screen volume level (0..1) -> sample multiplier, on a dB scale (0 = silent)."""
    if level <= 0.001:
        return 0.0
    return 10 ** ((min(level, 1.0) - 1.0) * VOLUME_RANGE_DB / 20)


def set_system_volume(percent):
    """Linux: turn the speaker's own volume to `percent` (and unmute), so the app's volume control
    covers the whole range. Tries PipeWire, then PulseAudio, then ALSA."""
    if percent is None or not sys.platform.startswith("linux"):
        return
    import shutil
    import subprocess
    tries = [[["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "0"],
              ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{percent / 100:.2f}"]],
             [["pactl", "set-sink-mute", "@DEFAULT_SINK@", "0"],
              ["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{percent}%"]],
             [["amixer", "-q", "sset", "Master", f"{percent}%", "unmute"]],
             [["amixer", "-q", "sset", "PCM", f"{percent}%", "unmute"]]]
    for cmds in tries:
        if not shutil.which(cmds[0][0]):
            continue
        try:
            if all(subprocess.run(c, timeout=3, capture_output=True).returncode == 0 for c in cmds):
                print(f"[audio] speaker system volume set to {percent}% ({cmds[0][0]})")
                return
        except Exception:
            pass
    print("[audio] couldn't set the speaker's system volume (set it by hand if it's too quiet)")


def rounded_rect_mask(w, h, r):
    mask = np.zeros((h, w), np.uint8)
    r = max(1, min(r, w // 2, h // 2))
    cv2.rectangle(mask, (r, 0), (w - r - 1, h - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (w - 1, h - r - 1), 255, -1)
    for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)):
        cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return mask


def load_caption_font():
    for name in SUBTITLE_FONTS:
        try:
            return ImageFont.truetype(name, SUBTITLE_FONT_PX)
        except OSError:
            pass
    try:
        return ImageFont.load_default(SUBTITLE_FONT_PX)
    except TypeError:
        return ImageFont.load_default()


class RobotScreen:
    def __init__(self):
        self.W = int(round(SCREEN_SIZE_IN[0] * SCREEN_PPI))
        self.H = int(round(SCREEN_SIZE_IN[1] * SCREEN_PPI))
        self.sub_h = int(round(SUBTITLE_AREA_IN * SCREEN_PPI))
        m = SCREEN_MARGIN_PX
        self.eye_rect = (m, m, self.W - m, self.H - self.sub_h)
        x0, y0, x1, y1 = self.eye_rect
        self.eye_size = (x1 - x0, y1 - y0)
        self.mask = rounded_rect_mask(*self.eye_size, SCREEN_CORNER_PX) > 127
        d, gap, inset = VOLUME_BUTTON_PX, 8, 12        # volume buttons: top left corner, stacked
        bx = x0 + inset
        self.buttons = {"vol_up": (bx, y0 + inset, bx + d, y0 + inset + d),
                        "vol_down": (bx, y0 + inset + d + gap, bx + d, y0 + inset + 2 * d + gap)}
        self.icons = {(name, pressed): self._make_button(d, 3 if name == "vol_up" else 1, pressed)
                      for name in self.buttons for pressed in (False, True)}
        self.pressed = {}                             # button -> time the press highlight ends
        self.volume_shown_until = 0.0
        self.font = load_caption_font()

    def click(self, x, y, now):
        for name, (a, b, c, d) in self.buttons.items():
            if a <= x <= c and b <= y <= d:
                step = VOLUME_STEP if name == "vol_up" else -VOLUME_STEP
                VOLUME.value = round(min(1.0, max(0.0, VOLUME.value + step)), 2)
                self.volume_shown_until = now + VOLUME_SLIDER_SEC
                self.pressed[name] = now + 0.15
                return name
        return None

    @staticmethod
    def _make_button(d, waves, pressed):
        """A light-grey squircle button with a speaker icon and `waves` sound waves, drawn at 4x and
        scaled down (smooth edges). Returns (colour, alpha) to blend onto the screen."""
        S = 4
        n = d * S
        c, r = n / 2.0, n / 2.0 - S
        yy, xx = (np.mgrid[0:n, 0:n].astype(np.float32) + 0.5 - c) / r
        sq = np.abs(xx) ** 4 + np.abs(yy) ** 4                  # squircle: |x|^4 + |y|^4 <= 1
        alpha = (sq <= 1.0).astype(np.float32)
        border = (sq > (1.0 - 2.2 * S / r) ** 4) & (sq <= 1.0)  # thin grey rim just inside the edge
        fill = 205 if pressed else 236
        col = np.zeros((n, n, 3), np.float32)
        col[alpha > 0] = fill
        col[border] = 190
        # speaker (box + cone), shifted left so the waves fit inside the circle
        ox = c - 0.16 * r
        u = r
        k = (0, 0, 0)
        cv2.rectangle(col, (int(ox - 0.42 * u), int(c - 0.15 * u)), (int(ox - 0.20 * u), int(c + 0.15 * u)), k, -1)
        cone = np.array([[ox - 0.22 * u, c - 0.15 * u], [ox + 0.06 * u, c - 0.40 * u],
                         [ox + 0.06 * u, c + 0.40 * u], [ox - 0.22 * u, c + 0.15 * u]], np.int32)
        cv2.fillPoly(col, [cone], k, cv2.LINE_AA)
        th = max(1, int(0.075 * u))
        for i in range(waves):
            rr = int((0.24 + 0.17 * i) * u)
            cv2.ellipse(col, (int(ox + 0.06 * u), int(c)), (rr, rr), 0, -48, 48, k, th, cv2.LINE_AA)
        col = cv2.resize(col, (d, d), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(alpha, (d, d), interpolation=cv2.INTER_AREA)[..., None]
        return col, alpha

    def _slider(self, img, level, alpha):
        """A small horizontal volume slider to the right of the buttons: grey track, dark fill up
        to the level, a round knob and the percentage."""
        _, b, c, _ = self.buttons["vol_up"]
        _, _, _, d = self.buttons["vol_down"]
        x0, x1, y = c + 22, c + 22 + 150, (b + d) // 2
        a, bb = max(0, x0 - 14), min(self.W, x1 + 70)
        region = img[y - 22:y + 22, a:bb]
        layer = region.copy()
        ox, oy = a, y - 22
        p = lambda x, yy: (int(x - ox), int(yy - oy))
        cv2.line(layer, p(x0, y), p(x1, y), (205, 205, 205), 10, cv2.LINE_AA)        # track
        xl = int(x0 + (x1 - x0) * max(0.0, min(1.0, level)))
        if xl > x0:
            cv2.line(layer, p(x0, y), p(xl, y), (45, 45, 45), 10, cv2.LINE_AA)       # filled part
        cv2.circle(layer, p(xl, y), 11, (255, 255, 255), -1, cv2.LINE_AA)            # knob
        cv2.circle(layer, p(xl, y), 11, (45, 45, 45), 2, cv2.LINE_AA)
        cv2.putText(layer, f"{int(round(level * 100))}%", p(x1 + 16, y + 7), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (45, 45, 45), 2, cv2.LINE_AA)
        cv2.addWeighted(layer, alpha, region, 1 - alpha, 0, dst=region)

    def _button(self, img, name, now):
        a, b, c, d = self.buttons[name]
        col, alpha = self.icons[(name, now < self.pressed.get(name, 0.0))]
        under = img[b:d, a:c].astype(np.float32)
        img[b:d, a:c] = (col * alpha + under * (1.0 - alpha)).astype(np.uint8)

    def _fits(self, words):
        return len(words) <= SUBTITLE_MAX_WORDS and self.font.getlength(" ".join(words)) <= self.W - 24

    def caption(self, text):
        """The caption line being spoken. Each sentence is split into single-line chunks of at most
        SUBTITLE_MAX_WORDS and the newest chunk is shown, so the line doesn't scroll word by word.
        A sentence never ends on a lonely 1-2 word chunk: those are rebalanced with the chunk before."""
        sentences = re.findall(r"[^.!?]+[.!?]*", text)
        words = sentences[-1].split() if sentences else []
        if not words and len(sentences) > 1:
            words = sentences[-2].split()
        chunks, cur = [], []
        for w in words:
            if cur and not self._fits(cur + [w]):
                chunks.append(cur)
                cur = [w]
            else:
                cur = cur + [w]
        if cur:
            chunks.append(cur)
        if not chunks:
            return ""
        if len(chunks) > 1 and len(chunks[-1]) <= 2 and words[-1][-1:] in ".!?":
            both = chunks[-2] + chunks[-1]
            for cut in range(len(both) // 2, len(both)):      # most even split where both halves fit
                if self._fits(both[:cut]) and self._fits(both[cut:]):
                    return " ".join(both[cut:])
        return " ".join(chunks[-1])

    def render(self, eye_img, subtitle, now):
        img = np.zeros((self.H, self.W, 3), np.uint8)
        x0, y0, x1, y1 = self.eye_rect
        roi = img[y0:y1, x0:x1]
        roi[self.mask] = eye_img[self.mask]
        self._button(img, "vol_up", now)
        self._button(img, "vol_down", now)
        if now < self.volume_shown_until:               # volume slider next to the buttons, fades out
            fade = min(1.0, (self.volume_shown_until - now) / 0.4)
            self._slider(img, VOLUME.value, fade)
        line = self.caption(subtitle) if subtitle else ""
        if line:
            strip = Image.fromarray(np.ascontiguousarray(img[y1:]))
            draw = ImageDraw.Draw(strip)
            l, t, r, b = draw.textbbox((0, 0), line, font=self.font)
            x = (self.W - (r - l)) // 2 - l
            y = (strip.height - (b - t)) // 2 - t
            draw.text((x, y), line, font=self.font, fill=(255, 255, 255))
            img[y1:] = np.asarray(strip)
        return img


# =====================================================================
# Conversation state (filled from GPT-Live events, read by vision/UI)
# =====================================================================

class _Stamp:
    value = 0.0


PLAY_T = _Stamp()      # replaced in main(): time the robot's audio was last audible (set by the audio process)


class ConvState:
    def __init__(self):
        self.lock = threading.Lock()
        self.last_user_t = 0.0
        self.last_gpt_t = 0.0
        self.gpt_line = ""

    def on_user(self, delta):
        with self.lock:
            if delta.strip():
                self.last_user_t = time.time()

    def on_gpt(self, delta):
        now = time.time()
        with self.lock:
            if now - self.last_gpt_t > SUBTITLE_NEW_LINE_GAP_SEC or self.last_user_t > self.last_gpt_t:
                self.gpt_line = ""
            self.gpt_line += delta
            self.last_gpt_t = now

    def active(self, now):
        with self.lock:
            last = max(self.last_user_t, self.last_gpt_t, PLAY_T.value)
        return now - last < CONVERSATION_IDLE_SEC

    def user_speaking(self, now):
        with self.lock:
            return now - self.last_user_t < 1.0

    def robot_speaking(self, now, hold):
        return now - PLAY_T.value < hold

    def subtitle(self, now):
        with self.lock:
            last = max(self.last_gpt_t, PLAY_T.value)
            return self.gpt_line.strip() if now - last < SUBTITLE_HOLD_SEC else ""


CONV = ConvState()


# =====================================================================
# Robot behaviour: GPT-Live updates, greeting newcomers, who to look at, waving
# =====================================================================

class RobotBody:
    """The robot's motors: three hobby servos on a PCA9685 board, driven through Adafruit ServoKit.
    Everything else in the program only calls the methods below.

    The arm moves straight to the angle it is given. The head (tilt + turn) is given a GOAL in degrees
    from straight ahead; a small thread (SERVO_UPDATE_HZ) glides the head to it, so the head moves
    smoothly even though new goals only arrive once per camera frame. If the servo board can't be
    opened the program still runs: the head angles are only simulated."""

    def __init__(self):
        self.kit = None
        self.lock = threading.RLock()
        self.running = False
        self.thread = None
        self.goal = [HEAD_PITCH_REST_DEG, HEAD_YAW_REST_DEG]   # where the head should be: [pitch, yaw] deg
        self.cur = list(self.goal)                              # where it is now (smoothed)
        self.arm_angle = float(ARM_REST)
        self.waving = False

    # ----- low level -----
    def _write(self, channel, servo_angle):
        """Send one angle (servo degrees) to one servo, clamped to its allowed range."""
        lo, hi = SERVO_RANGE[channel]
        angle = round(min(max(servo_angle, lo), hi), 1)
        if self.kit is not None:
            try:
                with self.lock:
                    self.kit.servo[channel].angle = angle
            except Exception as e:
                print(f"[robot] servo {channel}: {e}")
        return angle

    @staticmethod
    def head_servo_angles(pitch, yaw):
        """Head angles (deg from straight ahead) -> (tilt servo, turn servo) angles."""
        return TILT_REST + TILT_SIGN * pitch, TURN_REST + TURN_SIGN * yaw

    def start(self):
        if ServoKit is None:
            print("[robot] body: adafruit_servokit is not installed: running without servos")
        else:
            try:
                self.kit = ServoKit(channels=SERVO_BOARD_CHANNELS)
                if SERVO_PULSE_RANGE:
                    for ch in SERVO_RANGE:
                        self.kit.servo[ch].set_pulse_width_range(*SERVO_PULSE_RANGE)
                print("[robot] body: servo board ready")
            except Exception as e:
                print(f"[robot] body: can't open the servo board ({e}): running without servos")
                self.kit = None
        self.goal = [HEAD_PITCH_REST_DEG, HEAD_YAW_REST_DEG]
        self.cur = list(self.goal)
        self.arm_angle = float(ARM_REST)
        tilt, turn = self.head_servo_angles(*self.cur)
        self._write(ARM_CHANNEL, ARM_REST)                   # default positions
        self._write(TILT_CHANNEL, tilt)
        self._write(TURN_CHANNEL, turn)
        self.running = True
        self.thread = threading.Thread(target=self._head_loop, daemon=True)
        self.thread.start()

    def _head_loop(self):
        """Glide the head toward its goal and write the two head servos (own thread)."""
        last = time.monotonic()
        sent = {}
        while self.running:
            time.sleep(1.0 / SERVO_UPDATE_HZ)
            now = time.monotonic()
            a = ema_alpha(now - last, SERVO_SMOOTH_SEC)
            last = now
            with self.lock:
                for i in (0, 1):
                    self.cur[i] += a * (self.goal[i] - self.cur[i])
                tilt, turn = self.head_servo_angles(*self.cur)
            for ch, ang in ((TILT_CHANNEL, tilt), (TURN_CHANNEL, turn)):
                if abs(ang - sent.get(ch, 1e9)) >= SERVO_MIN_STEP_DEG:   # skip tiny changes
                    sent[ch] = ang
                    self._write(ch, ang)

    # ----- what the rest of the program uses -----
    def set_head_pitch(self, deg):
        """Tilt the head: 0 = straight ahead, + = up (the goal; the head glides there)."""
        with self.lock:
            self.goal[0] = deg

    def set_head_yaw(self, deg):
        """Turn the head: 0 = straight ahead, + = to the robot's left."""
        with self.lock:
            self.goal[1] = deg

    def pose(self):
        """(pitch, yaw) the head is at right now, in degrees from straight ahead."""
        with self.lock:
            return self.cur[0], self.cur[1]

    def set_arm(self, deg):
        self.arm_angle = self._write(ARM_CHANNEL, deg)

    def wave(self, track_id):
        """Wave the arm once (runs in the background so the camera loop never waits)."""
        if self.waving:
            return
        self.waving = True
        print(f"[robot] wave (person #{track_id})")

        def run():
            try:
                for angle in ARM_WAVE_ANGLES:
                    self.set_arm(angle)
                    time.sleep(ARM_WAVE_STEP_SEC)
            finally:
                self.set_arm(ARM_REST)
                self.waving = False
        threading.Thread(target=run, daemon=True).start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        tilt, turn = self.head_servo_angles(HEAD_PITCH_REST_DEG, HEAD_YAW_REST_DEG)
        self._write(ARM_CHANNEL, ARM_REST)                   # everything back to the default positions
        self._write(TILT_CHANNEL, tilt)
        self._write(TURN_CHANNEL, turn)
        if RELAX_SERVOS_ON_EXIT and self.kit is not None:
            time.sleep(0.8)                                  # let them get there, then let go
            for ch in SERVO_RANGE:
                try:
                    self.kit.servo[ch].angle = None
                except Exception:
                    pass


BODY = RobotBody()


def on_wave(track_id):
    """The robot should wave its arm toward this person now."""
    BODY.wave(track_id)


def camera_half_fovs(frame_w, frame_h):
    """Half the camera's field of view, (horizontal, vertical), in degrees."""
    half_v = CAMERA_VFOV_DEG / 2
    if CAMERA_HFOV_DEG:
        return CAMERA_HFOV_DEG / 2, half_v
    return math.degrees(math.atan(math.tan(math.radians(half_v)) * frame_w / frame_h)), half_v


def pixel_to_deg(norm, half_fov):
    """Where something is in the picture (-1 = edge, 0 = middle, +1 = other edge) -> its angle off the
    camera's axis in degrees. (A pinhole camera: the picture position goes with tan(angle).)"""
    return math.degrees(math.atan(norm * math.tan(math.radians(half_fov))))


def deg_to_pixel(deg, half_fov):
    """The other way round: an angle off the camera's axis -> picture position (-1 .. +1)."""
    return math.tan(math.radians(deg)) / math.tan(math.radians(half_fov))


class HeadAxis:
    """One joint of the neck (tilt or turn): deadband, proportional control and a speed limit."""

    def __init__(self, rest, limits):
        self.rest, self.limits = rest, limits
        self.angle = rest               # what the head is being asked to do (degrees from straight ahead)
        self.moving = False             # started because people were off-centre: finish centring them

    def update(self, want, half_fov, dt, go_rest=False):
        """want = the head angle that would put the people in the middle (None = nobody to follow)."""
        target, speed = self.angle, HEAD_MAX_SPEED_DPS
        if want is not None:
            err = abs(want - self.angle)
            if err > HEAD_DEADBAND * half_fov:               # far enough off-centre: start moving...
                self.moving = True
            elif err < 0.25 * HEAD_DEADBAND * half_fov:      # ...and keep going until they're centred
                self.moving = False
            if self.moving:
                target = want
        else:
            self.moving = False
            if go_rest:
                target, speed = self.rest, HEAD_RETURN_SPEED_DPS
        target = min(max(target, self.limits[0]), self.limits[1])
        step = HEAD_GAIN * (target - self.angle) * dt        # close a fraction of the gap each frame...
        lim = speed * dt                                     # ...but never faster than the speed limit
        self.angle += max(-lim, min(lim, step))
        return self.angle


class HeadController:
    """Tilts and turns the head so the people in front stay centred in the picture: the middle between
    the highest and lowest (and leftmost and rightmost) face when there are several (the eyes still
    look at whoever is talking). The eyes are aimed relative to the head, so while the head catches up
    they drift back toward the middle and keep looking at the person, like a person's eyes do.

    How the picture becomes servo angles (camera on the head):
      1. where is the face in the picture?  -1 .. +1 from the centre, in each direction
      2. how many degrees off the camera's axis is that?  (pixel_to_deg, from the field of view)
      3. the head angle that would centre it = where the head is now + that offset
      4. move a fraction of the way there each frame (HEAD_GAIN), at most HEAD_MAX_SPEED_DPS
    Because the camera moves with the head, the face drifts toward the middle as the head moves, and
    the movement stops by itself. The RobotBody turns head degrees into servo angles."""

    def __init__(self, body):
        self.body = body
        self.pitch_axis = HeadAxis(HEAD_PITCH_REST_DEG, HEAD_PITCH_LIMITS_DEG)
        self.yaw_axis = HeadAxis(HEAD_YAW_REST_DEG, HEAD_YAW_LIMITS_DEG)
        self.pitch, self.yaw = HEAD_PITCH_REST_DEG, HEAD_YAW_REST_DEG
        self.last_seen = -1e9

    def update(self, att, now, dt, frame_w, frame_h):
        """Returns (pitch, yaw): the head angles now being asked for, degrees from straight ahead."""
        vis = [t for t in att.tracks if t.confirmed and t.visible]
        people = [t for t in vis if t.cls == "active"] or [t for t in vis if t.cls == "interested"]
        half_h, half_v = camera_half_fovs(frame_w, frame_h)
        want_pitch = want_yaw = None
        if people:
            self.last_seen = now
            # picture positions of the faces. The picture is mirrored, so +x = the robot's LEFT.
            xs = [((t.box[0] + t.box[2] / 2) / frame_w) * 2 - 1 for t in people]     # -1 left .. +1 right
            ys = [((t.box[1] + 0.4 * t.box[3]) / frame_h) * 2 - 1 for t in people]   # -1 top .. +1 bottom
            mid_x, mid_y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            # camera on the head: the picture moves with it, so this is a correction from where the head is
            # now. Camera fixed in the body: the face's angle is an absolute head angle.
            pitch_now, yaw_now = self.body.pose() if CAMERA_ON_HEAD else (HEAD_PITCH_REST_DEG, HEAD_YAW_REST_DEG)
            want_yaw = yaw_now + pixel_to_deg(mid_x, half_h)         # face on the right of the picture -> turn left
            want_pitch = pitch_now - pixel_to_deg(mid_y, half_v)     # face above the middle -> tilt up
        go_rest = not people and now - self.last_seen > HEAD_RETURN_AFTER_SEC
        self.pitch = self.pitch_axis.update(want_pitch, half_v, dt, go_rest)
        self.yaw = self.yaw_axis.update(want_yaw, half_h, dt, go_rest)
        self.body.set_head_pitch(round(self.pitch, 2))
        self.body.set_head_yaw(round(self.yaw, 2))
        return self.pitch, self.yaw

    def pan_px(self, frame_w, frame_h):
        """How far the head is turned from straight ahead, in picture pixels (0 if the camera doesn't turn with
        it). The attention system adds this to face positions so a turning head isn't mistaken for a walking
        person."""
        if not (HEAD_TRACKING and CAMERA_ON_HEAD):
            return 0.0
        half_h, _ = camera_half_fovs(frame_w, frame_h)
        return deg_to_pixel(self.body.pose()[1], half_h) * frame_w / 2

    def eye_offset(self, frame_w, frame_h):
        """Correction for the eyes' aim (in their -1..1 units): none when the camera moves with the head;
        otherwise the head angles, so the eyes stay on the person as the head moves."""
        if CAMERA_ON_HEAD:
            return np.zeros(2)
        half_h, half_v = camera_half_fovs(frame_w, frame_h)
        pitch, yaw = self.body.pose()
        return np.array([-deg_to_pixel(yaw, half_h), deg_to_pixel(pitch, half_v)])


def track_pos(tr, frame_w, frame_h):
    x, y, w, h = tr.box
    p = np.array([((x + w / 2) / frame_w) * 2 - 1, ((y + 0.4 * h) / frame_h) * 2 - 1])
    return clip_box(p * FACE_GAIN)


def people_counts(att):
    tracks = [t for t in att.tracks if t.confirmed]
    return (len(tracks), sum(t.cls == "active" for t in tracks), sum(t.cls == "interested" for t in tracks))


def vision_msg(att, event, todo):
    """One consistent format for every update GPT-Live gets."""
    n, m, _ = people_counts(att)
    return f"[Vision update] EVENT: {event} PEOPLE: {n} in view, {m} active. DO: {todo}"


class Behavior:
    """Persistent state from the flow chart (who is here, is a conversation in progress) and the
    robot's reactions: GPT-Live updates, greeting newcomers, who to look at, waving.

    "Engaged" = ACTIVE (close + facing). During a conversation GPT-Live is told when the NUMBER of
    engaged people changes (face IDs come and go when the camera loses someone; the count is what
    matters). The session manager sends the opening greeting itself.
      more people than GPT-Live knows about -> "someone walked up": sent at once, greet right away
      fewer, for LEAVE_CONFIRM_SEC          -> "someone walked away": a low-priority note, sent when
                                               the robot is quiet, and GPT-Live says nothing about it
      nobody left                           -> no message (the session ends by itself)
    Someone who shows up where an engaged person vanished less than FACE_MEMORY_SEC ago is the same
    person coming back: no greeting.
    """

    def __init__(self, post_guidance):
        self.post = post_guidance
        self.events = queue.Queue()
        self.engaged = set()
        self.att_since = {}
        self.partner = None             # who the conversation is with
        self.greet_id, self.greet_until = None, 0.0
        self.focus_id, self.focus_until = None, 0.0
        self.int_since = {}             # interested (not yet waved at) -> since
        self.waved = set()
        self.last_wave_t = -1e9
        self.wave_id, self.wave_show_until = None, 0.0
        self.last_active_seen_t = -1e9  # last time an engaged person was actually visible
        self.engaged_box = {}           # engaged id -> last box seen
        self.lost_spots = collections.deque(maxlen=10)   # (time, box) where engaged people vanished
        self.returned = set()           # engaged ids that are someone coming back (not greeted)
        self.told_n = 0                 # engaged people GPT-Live currently knows about
        self.known_ids = set()          # their face IDs (to tell who is new)
        self.absorb = False             # conversation started by someone talking: their arrival is silent
        self.fewer_since = None         # when the count first dropped below told_n
        self.prev_convo = False

    def on_attention_change(self, tid, old, new, now):
        self.events.put((tid, old, new, now))

    def _track(self, att, tid):
        return next((t for t in att.tracks if t.confirmed and t.id == tid), None)

    def _returning(self, tr, now):
        """A face that became active where an active face vanished less than FACE_MEMORY_SEC ago
        is the same person coming back (e.g. the camera lost them for a while)."""
        return tr is not None and any(now - t < FACE_MEMORY_SEC and center_dist(box, tr.box)[0] <= 3.0
                                      for t, box in self.lost_spots)

    def _lose(self, tid, now):
        if tid in self.engaged_box:
            self.lost_spots.append((now, self.engaged_box.pop(tid)))
        self.returned.discard(tid)
        self.engaged.discard(tid)
        if tid == self.partner:
            self.partner = None

    def update(self, att, now, frame_w, frame_h, convo):
        """convo = a conversation is in progress (live, activated GPT-Live session)."""
        visible = [t for t in att.tracks if t.confirmed and t.visible]

        # ---- attention events ----
        while not self.events.empty():
            tid, old, new, t = self.events.get()
            if new is None:                                   # face gone
                self.att_since.pop(tid, None)
                self.int_since.pop(tid, None)
                self.waved.discard(tid)
                self._lose(tid, now)
            elif new == "active":
                if tid not in self.engaged:
                    self.att_since.setdefault(tid, t)
            elif old == "active":                             # walked away but still in view
                self.att_since.pop(tid, None)
                self._lose(tid, now)

        # ---- confirm arrivals ----
        for tid, t in list(self.att_since.items()):
            tr = self._track(att, tid)
            if tr is None or tr.cls != "active":
                del self.att_since[tid]
                continue
            if now - t < ENTER_CONFIRM_SEC:
                continue
            del self.att_since[tid]
            self.engaged.add(tid)
            if self._returning(tr, now):                      # same person back after the camera
                self.returned.add(tid)                        # lost them: don't greet them again
        for t in visible:
            if t.id in self.engaged:
                self.engaged_box[t.id] = t.box
        if any(t.id in self.engaged for t in att.tracks if t.confirmed and (t.visible or t.dropout)):
            self.last_active_seen_t = now                     # a face lost in place still counts as here

        # ---- who GPT-Live should know about (by count) ----
        here = [t for t in att.tracks if t.confirmed and t.id in self.engaged and (t.visible or t.dropout)]
        self._count_changes(att, here, now, convo)
        if self.partner is None or not any(t.id == self.partner for t in here):
            self.partner = max(here, key=lambda t: t.box[2] * t.box[3]).id if here else None

        # ---- eyes: greeting look > current speaker ----
        look, happy = None, False
        if self.greet_id is not None:
            tr = self._track(att, self.greet_id)
            if now < self.greet_until and tr is not None and tr.visible:
                look, happy = track_pos(tr, frame_w, frame_h), True
            else:
                self.greet_id = None
        talkers = sorted((t for t in visible if t.talking), key=lambda t: t.id)
        if not talkers:
            self.focus_id = None
        elif self.focus_id not in [t.id for t in talkers]:            # current speaker stopped
            self.focus_id = talkers[0].id
            self.focus_until = now + random.uniform(*SPEAKER_SWITCH_SEC)
        elif len(talkers) > 1 and now >= self.focus_until:            # several talking: take turns
            ids = [t.id for t in talkers]
            self.focus_id = ids[(ids.index(self.focus_id) + 1) % len(ids)]
            self.focus_until = now + random.uniform(*SPEAKER_SWITCH_SEC)
        if look is None and self.focus_id is not None:
            look = track_pos(self._track(att, self.focus_id), frame_w, frame_h)
        someone_talking = bool(talkers) or CONV.user_speaking(now)

        # ---- wave: a NEW INTERESTED person (facing, not close); nobody active, no conversation ----
        active_here = any(t.cls == "active" for t in visible)
        for tr in visible:
            if tr.cls == "interested" and tr.id not in self.waved:
                self.int_since.setdefault(tr.id, now)
            else:
                self.int_since.pop(tr.id, None)
        for tid in list(self.int_since):
            if not any(t.id == tid for t in visible):
                del self.int_since[tid]
        wave = {"state": "idle", "id": None, "left": 0.0}
        if now < self.wave_show_until:
            wave = {"state": "wave", "id": self.wave_id, "left": 0.0}
        elif self.int_since:
            tid, since = min(self.int_since.items(), key=lambda kv: kv[1])
            cooldown = WAVE_COOLDOWN_SEC - (now - self.last_wave_t)
            if convo:
                wave = {"state": "blocked", "id": tid, "left": 0.0, "why": "in conversation"}
            elif active_here:
                wave = {"state": "blocked", "id": tid, "left": 0.0, "why": "someone is active"}
            elif now - since < WAVE_AFTER_SEC:
                wave = {"state": "soon", "id": tid, "left": WAVE_AFTER_SEC - (now - since)}
            elif cooldown > 0:
                wave = {"state": "cooldown", "id": tid, "left": cooldown}
            else:
                self.waved.add(tid)
                del self.int_since[tid]
                self.last_wave_t = now
                self.wave_id, self.wave_show_until = tid, now + 1.5
                on_wave(tid)
                wave = {"state": "wave", "id": tid, "left": 0.0}

        n, m, k = people_counts(att)
        return {"look": look, "happy": happy, "greet_id": self.greet_id, "convo": convo,
                "partner": self.partner, "focus_id": self.focus_id, "someone_talking": someone_talking,
                "wave": wave, "counts": (n, m), "n_interested": k, "n_engaged": len(self.engaged),
                "last_active_seen_t": self.last_active_seen_t,
                "n_approaching": sum(1 for t in visible if t.challenger is not None
                                     and CLASSES[t.challenger] == "active" and t.still_since is not None),
                "group": self._group(visible),
                "returning": any(t.id in self.returned for t in visible)}

    @staticmethod
    def _group(visible):
        """How many people (interested or active) showed up together with the first active person."""
        act = [t for t in visible if t.cls == "active"]
        if not act:
            return 0
        t0 = min(t.created for t in act)
        return sum(1 for t in visible if t.cls in ("interested", "active")
                   and abs(t.created - t0) <= GROUP_APPEAR_SEC)

    def _count_changes(self, att, here, now, convo):
        """Compare how many engaged people are here with how many GPT-Live knows about."""
        n = len(here)
        ids = {(t.id, t.created) for t in here}   # IDs get reused: key on the track itself
        if convo and not self.prev_convo:                     # conversation just started: the
            self.told_n, self.known_ids = n, set(ids)         # opening greeting covered these people
            self.absorb = n == 0                              # (n == 0: started by someone talking)
            self.fewer_since = None
        self.prev_convo = convo
        if not convo:
            self.told_n, self.known_ids, self.fewer_since = n, set(ids), None
            return
        new = [t for t in here if (t.id, t.created) not in self.known_ids]
        fresh = [t for t in new if t.id not in self.returned]   # not someone back where they vanished
        if new:
            if fresh and not self.absorb:                     # someone new: greet them right away
                k = len(fresh)
                newest = max(fresh, key=lambda t: t.created)
                self.greet_id, self.greet_until = newest.id, now + GREET_LOOK_SEC
                event = "Someone new just walked up and is facing you." if k == 1 else \
                    f"{k} new people just walked up and are facing you."
                todo = ("Greet them RIGHT NOW, even in the middle of a sentence: stop, say a short, warm hello "
                        "like \"Oh, hi there!\", then pick up where you left off.")
                self.post(vision_msg(att, event, todo), "vision", False, "arrive")
            self.absorb = False
            self.known_ids |= {(t.id, t.created) for t in new}
        if n > self.told_n:
            self.told_n, self.fewer_since = n, None
        elif n < self.told_n:                                 # fewer: wait to be sure they left
            self.fewer_since = self.fewer_since or now
            if now - self.fewer_since >= LEAVE_CONFIRM_SEC and n > 0:   # nobody left: session ends itself
                k = self.told_n - n
                event = ("Someone walked away." if k == 1 else f"{k} people walked away.") + \
                    f" {n} {'person is' if n == 1 else 'people are'} still with you."
                todo = ("Nothing. This is only a background note: don't say anything about it, and don't stop, "
                        "pause or change what you are saying.")
                self.post(vision_msg(att, event, todo), "vision", True, "leave")
                self.told_n, self.known_ids, self.fewer_since = n, set(ids), None
        else:
            self.fewer_since = None


def draw_robot_status(img, beh, session_text):
    """Session / wave / greeting / speaker labels in the top-right of the camera panel."""
    x = img.shape[1] - 10
    items = [(session_text, (0, 0, 0), (60, 200, 60) if beh["convo"] else (150, 150, 150))]
    w = beh["wave"]
    if w["state"] == "wave":
        items.append((f"WAVE -> #{w['id']}", (0, 0, 0), (40, 40, 230)))
    elif w["state"] == "soon":
        items.append((f"wave in {w['left']:.1f}s (#{w['id']} interested)", (0, 0, 0), (0, 165, 255)))
    elif w["state"] == "cooldown":
        items.append((f"wave cooldown {w['left']:.1f}s", (230, 230, 230), (70, 70, 70)))
    elif w["state"] == "blocked":
        items.append((f"no wave: {w['why']}", (230, 230, 230), (70, 70, 70)))
    if beh["greet_id"] is not None:
        items.append((f"GREETING #{beh['greet_id']}", (0, 0, 0), (255, 230, 80)))
    elif beh["focus_id"] is not None:
        items.append((f"looking at speaker #{beh['focus_id']}", (0, 0, 0), (255, 230, 80)))
    n, m = beh["counts"]
    items.append((f"in view {n}, active {m}, interested {beh['n_interested']}", (230, 230, 230), (70, 70, 70)))
    if "head_pitch" in beh:
        items.append((f"head tilt {beh['head_pitch']:+.0f}, turn {beh.get('head_yaw', 0.0):+.0f} deg",
                      (230, 230, 230), (70, 70, 70)))
    y = 30
    for text, fg, bg in items:
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (x - tw - 12, y - th - 7), (x, y + base + 3), bg, -1)
        cv2.putText(img, text, (x - tw - 6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, fg, 1, cv2.LINE_AA)
        y += th + 16


# =====================================================================
# Vision thread: camera -> attention + eye contact + behaviour -> images
# =====================================================================

class EyeAnimator(threading.Thread):
    """Animates and draws the robot screen at EYE_FPS in its own thread, so eye motion stays smooth
    however long the camera/vision loop takes. The vision loop only sets where to look and the mood."""

    def __init__(self, screen):
        super().__init__(daemon=True)
        self.screen = screen
        self.lock = threading.Lock()
        self.running = True
        self.target = np.zeros(2)
        self.contact = False
        self.force = None
        now = time.monotonic()
        self.style = StyleDirector(now)
        self.eyes = EyeRenderer(screen.eye_size, now)
        self.image = None
        self.frame_no = 0
        self.fps = 0.0

    def set(self, target, contact, force):
        with self.lock:
            self.target = np.asarray(target, dtype=float).copy()
            self.contact, self.force = contact, force

    def latest(self):
        with self.lock:
            return self.image, self.frame_no

    def run(self):
        period = 1.0 / EYE_FPS
        last = nxt = time.monotonic()
        while self.running:
            now = time.monotonic()
            dt = min(0.1, max(1e-3, now - last))
            last = now
            with self.lock:
                target, contact, force = self.target.copy(), self.contact, self.force
            params = self.style.update(now, contact, force=force)
            self.eyes.update(now, dt, target)
            wall = time.time()
            img = self.screen.render(self.eyes.draw(now, params), CONV.subtitle(wall), wall)
            with self.lock:
                self.image = img
                self.frame_no += 1
            self.fps += 0.05 * (1.0 / dt - self.fps)
            nxt += period
            delay = nxt - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                nxt = time.monotonic()            # running late: don't try to catch up


class VisionWorker(threading.Thread):
    def __init__(self, post_guidance):
        super().__init__(daemon=True)
        self.post = post_guidance
        self.lock = threading.Lock()
        self.running = True
        self.sizes = {"camera": (900, 430), "attention": (900, 250)}
        self.out = {}
        self.commands = queue.Queue()
        self.status = "starting camera..."
        self.screen = RobotScreen()
        self.anim = EyeAnimator(self.screen)
        self.frame_no = 0
        self.beh_state = None
        self.convo = False              # set by the session manager: conversation in progress
        self.render_panels = True       # False while the robot screen fills the window (panels hidden)
        self.session_text = "session: off"

    def set_size(self, name, w, h):
        with self.lock:
            self.sizes[name] = (max(50, w), max(50, h))

    def latest(self):
        with self.lock:
            return dict(self.out), self.beh_state

    def run(self):
        try:
            detector = FaceDetector()
            camera = open_camera()
        except Exception as e:
            self.status = f"camera/face model error: {e}"
            print("[vision]", self.status)
            return
        attention = AttentionSystem()
        behavior = Behavior(self.post)
        attention.listeners.append(behavior.on_attention_change)
        now = time.monotonic()
        gaze = GazeController(now)
        BODY.start()
        head = HeadController(BODY)
        self.anim.start()
        last = now
        self.status = "running"
        try:
            while self.running:
                frame = camera.read()
                if frame is None:
                    self.status = "camera frame not available"
                    time.sleep(0.1)
                    continue
                if CAMERA_ROTATE in (90, 180, 270):
                    frame = cv2.rotate(frame, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                                               270: cv2.ROTATE_90_COUNTERCLOCKWISE}[CAMERA_ROTATE])
                frame = cv2.flip(frame, 1)    # mirror: eyes follow the user naturally
                now = time.monotonic()
                wall = time.time()
                dt = min(0.1, max(1e-3, now - last))
                last = now
                fh, fw = frame.shape[:2]

                face = detector.detect(frame, dt)
                attention.pan_px = head.pan_px(fw, fh)     # a turning head isn't a person walking sideways
                attention.update(frame, detector.all_faces, wall, dt)
                beh = behavior.update(attention, wall, fw, fh, self.convo)
                if HEAD_TRACKING:
                    beh["head_pitch"], beh["head_yaw"] = head.update(attention, wall, dt, fw, fh)
                face_pos = face["pos"] if face is not None else None
                main = attention.main_track()
                contact = main is not None and main.eye_contact

                while not self.commands.empty():
                    cmd = self.commands.get()
                    if cmd == "s" and not AUTO_ROLE:
                        gaze.toggle_role(now, face_pos)
                    elif cmd == "t":
                        gaze.think(now, face_pos)
                    elif cmd == "c":
                        attention.calibrate()
                    elif cmd == "r":
                        attention.reset(wall)
                    elif cmd in ("0", "1", "2"):
                        self.anim.style.manual = {"0": None, "1": "normal", "2": "happy"}[cmd]

                if AUTO_ROLE and gaze.mode != "yield":          # role follows the robot's own audio
                    hold = SPEAKING_HOLD_SEC if gaze.role == "speaking" else 0.3
                    speaking = CONV.robot_speaking(wall, hold)
                    if speaking != (gaze.role == "speaking"):
                        gaze.toggle_role(now, face_pos)

                target = gaze.update(now, dt, face_pos, contact, someone_talking=beh["someone_talking"])
                if beh["look"] is not None:
                    target = beh["look"]
                if HEAD_TRACKING:                               # aim the eyes relative to the head
                    target = np.asarray(target, dtype=float) + head.eye_offset(fw, fh)
                self.anim.set(target, contact, "happy" if beh["happy"] else None)

                if not self.render_panels:        # hidden behind the full-window screen: skip drawing
                    with self.lock:
                        self.beh_state = beh
                    continue
                with self.lock:
                    cam_size, att_size = self.sizes["camera"], self.sizes["attention"]
                cam_img = draw_camera_panel(frame, gaze, self.anim.style, contact, now, cam_size, attention)
                draw_robot_status(cam_img, beh, self.session_text)
                att_img = attention.draw_panel(*att_size, wall)
                with self.lock:
                    self.out = {"camera": cam_img, "attention": att_img}
                    self.frame_no += 1
                    self.beh_state = beh
        finally:
            self.anim.running = False
            BODY.stop()
            attention.stop()
            camera.release()


# =====================================================================
# GPT-Live network: runs in its OWN PROCESS (websocket, microphone, speaker), so camera and
# vision work can never delay audio. Only small messages cross between the processes.
# =====================================================================

ui_q: "queue.Queue[dict]" = queue.Queue()   # events created in this (UI) process


def gpt_process(events_out, commands_in, volume, play_t, mic_on, api_key, instructions):
    """Child process: one GPT-Live session. events_out -> UI, commands_in <- UI.
    mic_on: microphone audio is only sent while this is 1 (a pre-connected session stays silent)."""
    import sounddevice as sd
    import websockets

    play = collections.deque()          # audio chunks waiting to be played
    play_lock = threading.Lock()        # shared with the audio callback thread
    buf = [bytearray()]
    bytes_per_sec = RATE * 2
    silent_run = [0.0]                  # seconds of back-to-back silence received
    t_launch = time.time()
    timing = {"sent": None, "server": False, "heard": False, "text": False,   # opening request -> reply
              "chunks": 0, "gap": 0.0, "last": None}                        # server stream while waiting

    def note_time(text):
        events_out.put({"type": "_client.timing", "text": text})

    def peak(pcm):
        return max(int(pcm.max()), -int(pcm.min())) if pcm.size else 0

    def queued_sec():                   # call with play_lock held
        return (len(buf[0]) + sum(len(c) for c in play)) / bytes_per_sec

    def flush_audio():
        with play_lock:
            play.clear()
            buf[0] = bytearray()

    streams = []                        # open mic/speaker streams

    def release_audio():
        while streams:
            st = streams.pop()
            try:
                st.abort()                        # stop right away (don't wait for queued buffers)
                st.close()
            except Exception:
                pass

    def trim_audio(keep_sec):
        """Keep only the next keep_sec of queued robot audio (lets a greeting come right away)."""
        keep = int(keep_sec * bytes_per_sec) // 2 * 2
        with play_lock:
            data = bytes(buf[0]) + b"".join(play)
            if len(data) > keep:
                play.clear()
                buf[0] = bytearray(data[:keep])
                return (len(data) - keep) / bytes_per_sec
        return 0.0

    def pick_device(kind, device):
        """The device to use. With no setting this is the system default, but when the audio
        system has no default (PortAudio's "device -1", e.g. started over SSH) it falls back to
        PipeWire/PulseAudio, then the first USB device, then the first device at all."""
        if device is not None:
            return device
        chans = "max_input_channels" if kind == "input" else "max_output_channels"
        try:
            default = sd.default.device[0 if kind == "input" else 1]
            if default is not None and default >= 0:
                return None                       # a real default exists: use it
        except Exception:
            pass
        devs = [(i, d) for i, d in enumerate(sd.query_devices()) if d[chans] > 0]
        if not devs:
            raise RuntimeError(f"no audio {kind} device found (is the "
                               f"{'microphone' if kind == 'input' else 'speaker'} plugged in?)")
        for words in (("pipewire", "pulse", "default"), ("usb",)):
            for i, d in devs:
                if any(w in d["name"].lower() for w in words):
                    return i
        return devs[0][0]

    def device_rate(kind, device):
        """RATE if the device supports it, otherwise the device's own default rate."""
        check = sd.check_input_settings if kind == "input" else sd.check_output_settings
        try:
            check(device=device, samplerate=RATE, channels=1, dtype="int16")
            return RATE
        except Exception:
            return int(sd.query_devices(device, kind)["default_samplerate"])

    def to_rate(data, src, dst):
        """Convert 16-bit mono PCM between sample rates (2:1 by averaging, else linear)."""
        x = np.frombuffer(data, np.int16).astype(np.float32)
        if src == 2 * dst and len(x) % 2 == 0:
            y = x.reshape(-1, 2).mean(axis=1)
        else:
            n = int(round(len(x) * dst / src))
            y = np.interp(np.arange(n) * (src / dst), np.arange(len(x)), x)
        return np.clip(y, -32768, 32767).astype(np.int16).tobytes()

    rs = {"src": np.zeros(0, np.float32), "pos": 0.0}    # speaker resampling state

    async def main():
        loop = asyncio.get_running_loop()
        mic_dev = pick_device("input", MIC_DEVICE)
        spk_dev = pick_device("output", SPEAKER_DEVICE)
        mic_rate = device_rate("input", mic_dev)
        spk_rate = device_rate("output", spk_dev)
        for kind, dev in (("mic", mic_dev), ("speaker", spk_dev)):
            if dev is not None and dev != MIC_DEVICE and dev != SPEAKER_DEVICE:
                print(f"[audio] no default {kind}: using device {dev} "
                      f"({sd.query_devices(dev)['name']})")
        if mic_rate != RATE or spk_rate != RATE:
            print(f"[audio] mic at {mic_rate} Hz, speaker at {spk_rate} Hz (converted to/from {RATE} Hz)")
        mic_q: asyncio.Queue = asyncio.Queue()
        started, closed = asyncio.Event(), asyncio.Event()

        def mic_callback(indata, frames, time_info, status):
            if not started.is_set():              # nothing before the session starts (no backlog)
                return
            if mic_on.value:
                data = bytes(indata)
                if mic_rate != RATE:
                    data = to_rate(data, mic_rate, RATE)
            elif MUTED_SEND_SILENCE:              # held back: send silence of the same length, so the
                data = bytes(int(round(frames * RATE / mic_rate)) * 2)   # stream keeps real-time pace
            else:
                return
            loop.call_soon_threadsafe(mic_q.put_nowait, data)

        def take(need):
            with play_lock:
                while len(buf[0]) < need and play:
                    buf[0] += play.popleft()
                chunk, buf[0] = buf[0][:need], buf[0][need:]
            return chunk

        def speaker_callback(outdata, frames, time_info, status):
            if spk_rate == RATE:
                need = frames * 2
                pcm = np.frombuffer(bytes(take(need)).ljust(need, b"\x00"), np.int16)
            else:                                 # speaker runs at its own rate: resample, keeping the
                step = RATE / spk_rate            # position between callbacks so there are no clicks
                want = int(rs["pos"] + step * (frames - 1)) + 2
                more = max(0, want - len(rs["src"]))
                new = np.frombuffer(bytes(take(more * 2)).ljust(more * 2, b"\x00"), np.int16)
                src = np.concatenate([rs["src"], new.astype(np.float32)])
                pcm = np.interp(rs["pos"] + step * np.arange(frames), np.arange(len(src)), src).astype(np.int16)
                pos = rs["pos"] + step * frames
                k = min(int(pos), len(src))
                rs["src"], rs["pos"] = src[k:], pos - k
            if peak(pcm) > AUDIO_SILENCE_PEAK:
                play_t.value = time.time()        # robot is audibly talking (gaze role, subtitles)
                if timing["sent"] and not timing["heard"]:
                    timing["heard"] = True
                    note_time(f"reply audible {play_t.value - timing['sent']:.2f} s after the opening request")
            gain = volume_gain(volume.value)
            outdata[:] = np.clip(pcm * gain, -32768, 32767).astype(np.int16).tobytes()

        async def send_mic(ws):
            await started.wait()                  # audio is only accepted after session.started
            while True:
                data = await mic_q.get()
                await ws.send(json.dumps({"type": "session.input_audio.append",
                                          "audio": base64.b64encode(data).decode()}))

        async def receive(ws):
            async for raw in ws:
                ev = json.loads(raw)
                t = ev["type"]
                if t == "session.output_audio.delta":
                    audio = base64.b64decode(ev["delta"])
                    silent = peak(np.frombuffer(audio[:len(audio) // 2 * 2], np.int16)) <= AUDIO_SILENCE_PEAK
                    silent_run[0] = silent_run[0] + len(audio) / bytes_per_sec if silent else 0.0
                    now_ = time.time()
                    if timing["sent"] and not timing["server"]:     # watch the stream while waiting
                        timing["chunks"] += 1
                        if timing["last"] is not None:
                            timing["gap"] = max(timing["gap"], now_ - timing["last"])
                        timing["last"] = now_
                    with play_lock:
                        lag = queued_sec()
                        # drop streamed silence once some is queued, so speech never waits behind it
                        drop = (AUDIO_MAX_LAG_SEC is not None and silent and lag > AUDIO_MAX_LAG_SEC
                                and silent_run[0] > AUDIO_KEEP_PAUSE_SEC)
                        if not drop:
                            play.append(audio)
                    if not silent and timing["sent"] and not timing["server"]:
                        timing["server"] = True
                        note_time(f"first reply speech from the server {time.time() - timing['sent']:.2f} s "
                                  f"after the opening request ({lag:.2f} s of audio was queued ahead of it; "
                                  f"while waiting the server sent {timing['chunks']} audio chunks, longest "
                                  f"gap {timing['gap']:.1f} s)")
                    ev = {**ev, "delta": f"<{len(audio)} bytes PCM16 audio{', silence' if silent else ''}>"}
                elif t == "session.output_transcript.delta" and timing["sent"] and not timing["text"]:
                    timing["text"] = True
                    note_time(f"first reply text from the server {time.time() - timing['sent']:.2f} s "
                              "after the opening request")
                elif t == "session.started":
                    started.set()
                    note_time(f"session ready {time.time() - t_launch:.2f} s after starting to connect")
                elif t == "session.closed":
                    closed.set()
                elif INTERRUPT_FLUSH and any(h in t for h in INTERRUPT_EVENT_HINTS):
                    flush_audio()                 # stop playing what was cut off right away
                    ev = {**ev, "_client_note": "local audio flushed"}
                events_out.put(ev)
                if t == "session.closed":
                    return

        async def commands(ws):
            """Guidance (sent once the session has started) and close requests from the UI."""
            def next_cmd():
                try:
                    return commands_in.get(timeout=0.2)   # short timeout so the process can exit
                except queue.Empty:
                    return None
            while True:
                cmd = await loop.run_in_executor(None, next_cmd)
                if cmd is None:
                    continue
                if cmd.get("cmd") == "guidance":
                    await started.wait()
                    await ws.send(json.dumps({"type": "session.instructions.append",
                                              "delegation_id": None, "content": cmd["text"]}))
                    if cmd.get("cut") is not None:
                        dropped = trim_audio(cmd["cut"])
                        if dropped > 0.05:
                            events_out.put({"type": "_client.timing",
                                            "text": f"newcomer: skipped {dropped:.1f} s of queued speech"})
                    if timing["sent"] is None:
                        timing["sent"] = time.time()
                elif cmd.get("cmd") == "close":
                    flush_audio()
                    release_audio()               # free the mic/speaker now, before the goodbye
                    try:
                        await ws.send(json.dumps({"type": "session.close"}))
                        await asyncio.wait_for(closed.wait(), timeout=5)
                    except Exception:
                        pass
                    await ws.close()              # ends receive() even if session.closed never came
                    return

        async with websockets.connect(URL, additional_headers={"Authorization": f"Bearer {api_key}"},
                                      open_timeout=10, ping_interval=20) as ws:
            events_out.put({"type": "_client.status", "text": "Connected, starting session..."})
            # session.start must be the first message on the socket.
            await ws.send(json.dumps({
                "type": "session.start",
                "session": {
                    "model": MODEL,
                    "instructions": instructions,
                    "audio": {"format": {"type": "audio/pcm", "rate": RATE},
                              "output": {"voice": VOICE}},
                    # Lets the model hand off search/reasoning to a backend model
                    # (hosted by OpenAI) while it keeps talking.
                    "delegation": {"type": "responses",
                                   "responses": {"model": DELEGATION_MODEL,
                                                 "tools": [{"type": "web_search"}],
                                                 "tool_choice": "auto"}},
                },
            }))
            # Opened by hand (not "with") so a closing session can let go of the mic and speaker at
            # once: the next session's process may need them before this one has finished closing.
            give_up = time.time() + 4.0
            while True:
                try:
                    mic_stream = sd.RawInputStream(device=mic_dev, samplerate=mic_rate, channels=1,
                                                   dtype="int16", blocksize=int(round(CHUNK * mic_rate / RATE)),
                                                   latency=AUDIO_LATENCY, callback=mic_callback)
                    try:
                        spk_stream = sd.RawOutputStream(device=spk_dev, samplerate=spk_rate, channels=1,
                                                        dtype="int16", latency=AUDIO_LATENCY,
                                                        callback=speaker_callback)
                    except Exception:
                        mic_stream.close()
                        raise
                    break
                except Exception as e:            # still held by the session that just closed: retry
                    busy = any(k in repr(e) for k in ("-9985", "unavailable", "busy", "Busy"))
                    if not busy or time.time() > give_up:
                        raise
                    await asyncio.sleep(0.2)
            streams.extend([mic_stream, spk_stream])
            for st in streams:
                st.start()
            try:
                tasks = [asyncio.create_task(send_mic(ws)), asyncio.create_task(commands(ws))]
                await receive(ws)                 # returns on session.closed or disconnect
                for t in tasks:
                    t.cancel()
            finally:
                release_audio()

    try:
        asyncio.run(main())
        events_out.put({"type": "_client.status", "text": "Off (session ended)"})
    except Exception as e:
        events_out.put({"type": "_client.error", "error": repr(e)})
        if "PortAudio" in repr(e):                # show which audio devices exist (for MIC_DEVICE etc.)
            try:
                print("[audio] devices:\n" + str(sd.query_devices()))
            except Exception:
                pass
        events_out.put({"type": "_client.status", "text": "Off (error)"})
    finally:
        events_out.put({"type": "_client.ended"})


class GptSession:
    """One GPT-Live process at a time (plus old ones finishing their close in the background, so
    a fresh session can start immediately). Lives in the UI process."""

    def __init__(self):
        self.proc = self.events = self.commands = self.mic_on = None
        self.closing = []               # (process, its event queue) still shutting down
        self.live = False               # session.started received
        self.activated = False          # a conversation is in progress (greeted or someone talked)
        self.started_at = 0.0
        self.user_spoke_t = 0.0         # last time speech was heard in this session
        self.crashed = False            # the process ended without us asking
        self.last_error = ""

    def running(self):
        return self.proc is not None and self.proc.is_alive()

    def start(self, activate=False, mic=False):
        if self.running():
            return
        if not API_KEY:
            ui_q.put({"type": "_client.error", "error": "OPENAI_API_KEY is not set (put it in .env)"})
            self.last_error, self.crashed = "OPENAI_API_KEY is not set", True
            return
        self.events, self.commands = mp.Queue(), mp.Queue()
        self.mic_on = mp.Value("b", 1 if (activate or mic) else 0)
        self.live, self.activated, self.crashed, self.last_error = False, activate, False, ""
        self.user_spoke_t = 0.0
        self.started_at = time.time()
        ui_q.put({"type": "_client.status", "text": "Connecting..."})
        self.proc = mp.Process(target=gpt_process, daemon=True,
                               args=(self.events, self.commands, VOLUME, PLAY_T, self.mic_on, API_KEY,
                                     ROBOT_INSTRUCTIONS + "\n\n" + VISION_INSTRUCTIONS))
        self.proc.start()

    def activate(self):
        if self.running():
            self.activated = True
            self.mic_on.value = 1

    def set_mic(self, on):
        if self.running() and bool(self.mic_on.value) != bool(on):
            self.mic_on.value = 1 if on else 0

    def mic_open(self):
        return self.running() and bool(self.mic_on.value)

    def stop(self):
        if self.proc is None:
            return
        if self.proc.is_alive():
            if self.live:
                self.commands.put({"cmd": "close"})
            else:
                self.proc.terminate()     # still connecting: nothing to close cleanly
            self.closing.append((self.proc, self.events))
        self.proc = None
        self.live = self.activated = False

    def send_guidance(self, text, cut_audio=None):
        """Queued if the session is still starting; the child sends it once it is live.
        cut_audio: also drop queued robot audio beyond this many seconds (for greeting newcomers)."""
        if self.running():
            self.commands.put({"cmd": "guidance", "text": text, "cut": cut_audio})
            return True
        return False

    def drain(self, limit=500):
        out = []
        if self.events is not None and self.proc is not None:
            try:
                for _ in range(limit):
                    ev = self.events.get_nowait()
                    t = ev.get("type")
                    if t == "session.started":
                        self.live = True
                    elif t == "_client.error":
                        self.last_error = str(ev.get("error", ""))
                    elif t in ("session.closed", "_client.ended"):
                        self.live = False
                    elif t == "session.input_transcript.delta":
                        CONV.on_user(ev.get("delta", ""))
                        if ev.get("delta", "").strip():
                            self.user_spoke_t = time.time()
                    elif t == "session.output_transcript.delta":
                        CONV.on_gpt(ev.get("delta", ""))
                    if t != "_client.ended":
                        out.append(ev)
            except queue.Empty:
                pass
            if not self.proc.is_alive():                    # ended without stop(): crash/disconnect
                self.proc, self.live, self.activated, self.crashed = None, False, False, True
        for proc, q in list(self.closing):                  # keep old sessions' queues flowing
            try:
                while True:
                    q.get_nowait()
            except queue.Empty:
                pass
            if not proc.is_alive():
                self.closing.remove((proc, q))
        return out

    def state(self):
        if not self.running():
            return "off"
        if not self.live:
            return "connecting"
        return "live" if self.activated else ("listening" if self.mic_open() else "ready")


class SessionManager:
    """The flow chart's conversation logic (runs in the UI loop). One source of truth for the
    session state shown in the UI.

    Auto mode:
      no session   -> someone interested/active is seen: pre-connect (prewarm), mic open, so they
                      can talk first; GPT-Live never talks first.
      prewarm      -> nobody interested/active for PREWARM_END_AFTER_SEC (and nobody talked): close it
      prewarm      -> someone speaks: that is the conversation (no greeting needed)
                   -> someone becomes ACTIVE without having spoken: greeting update = conversation
      conversation -> no active person seen and nobody spoke for SESSION_END_AFTER_SEC: end it
                      (after the robot finishes its sentence); whoever comes next gets a fresh session
      prewarm nobody talked in for PREWARM_MAX_SEC: close it
    Stop button: ends the session now and pauses auto until everyone has left the camera view,
                 so it doesn't come straight back for the same people.
    Start button: a manual conversation; only Stop ends it.
    Connection errors: reconnect a live conversation (rate-limited); never retry auth/config errors.
    """

    def __init__(self, gpt, vision):
        self.gpt, self.vision = gpt, vision
        self.auto = AUTO_SESSIONS
        self.manual = False             # started with the button: only the button ends it
        self.paused = False             # stopped with the button: auto waits until the scene is empty
        self.ending_since = None        # waiting for the robot to finish before ending
        self.reconnects = collections.deque(maxlen=20)
        self.reconnected = False
        self.prewarm_blocked = False
        self.prewarm_lost_since = None  # prewarm: when the last interested/active person went away
        self.ended_t = -1e9             # when the last conversation ended on its own (nobody there)
        self.was_conversation = False
        self.note = ""

    # ----- buttons -----
    def manual_start(self):
        self.paused, self.manual, self.ending_since = False, True, None
        self.note = "started by hand"
        if self.gpt.running():
            self.gpt.activate()
        else:
            self.gpt.start(activate=True)

    def manual_stop(self):
        self.manual, self.ending_since, self.was_conversation = False, None, False
        self.gpt.stop()
        clear_deferred()
        if self.auto:
            self.paused = True
            self.note = "stopped by hand: auto resumes once everyone has left"
        else:
            self.note = "stopped by hand"

    def set_auto(self, on):
        self.auto = on
        self.paused = False
        self.note = "" if on else "auto off: use Start/Stop"

    # ----- helpers -----
    def _open(self, beh, greet=True):
        """Start the conversation on a live session: mic on + the opening update."""
        n, m = beh["counts"]
        self.gpt.activate()
        self.was_conversation = True
        if not greet:
            return
        if self.reconnected:
            self.reconnected = False
            post_guidance(f"[Vision update] EVENT: Your connection dropped for a moment and you lost the "
                          f"conversation so far. PEOPLE: {n} in view, {m} active. DO: Say a short sorry, like "
                          "\"Sorry, I lost my train of thought there\", and ask what they'd like to know.", "vision")
            return
        group = max(m, beh.get("group", 1))
        if group >= 2:
            post_guidance(f"[Vision update] EVENT: A group of {group} people just walked up to you together. "
                          f"PEOPLE: {n} in view, {m} active. DO: Start talking immediately: say hi to the whole "
                          "group with \"you guys\" and introduce yourself in one short sentence (like \"Hey, you "
                          "guys! I'm MASSI, the hotel's robot assistant. What can I help you with?\"). No tools, "
                          "no looking anything up.", "vision", False, "arrive")
        else:
            post_guidance(f"[Vision update] EVENT: Someone just walked up to you and is facing you. "
                          f"PEOPLE: {n} in view, {m} active. DO: Start talking immediately: say hi and introduce "
                          "yourself in one short sentence (like \"Hi, I'm MASSI, the hotel's robot assistant. What "
                          "can I help you with?\"). No tools, no looking anything up.", "vision", False, "arrive")

    def _end(self, reason):
        self.gpt.stop()
        clear_deferred()
        self.ending_since, self.was_conversation = None, False
        self.note = reason

    # ----- every UI tick -----
    def tick(self, beh, now):
        g = self.gpt
        engaged = beh is not None and beh["n_engaged"] > 0
        nearby = beh is not None and (beh["counts"][0] > 0)
        if self.paused and not nearby:
            self.paused = False
            self.note = ""
        if not nearby:
            self.prewarm_blocked = False

        if g.crashed:                                          # process ended without being asked
            g.crashed = False
            err = g.last_error or ""
            fatal = any(k in err for k in ("401", "403", "API key", "api_key", "not set", "Unauthorized"))
            if fatal:
                self.paused, self.manual, self.was_conversation = True, False, False
                self.note = "connection refused (check the API key): not retrying"
            elif (self.manual or self.was_conversation) and engaged:
                if len([t for t in self.reconnects if now - t < 60]) >= RESTART_LIMIT:
                    self.paused, self.manual, self.was_conversation = True, False, False
                    self.note = "connection keeps failing: paused"
                else:
                    self.reconnects.append(now)
                    self.reconnected = True
                    self.note = "reconnecting after a disconnect"
                    g.start(activate=False)
            else:
                self.manual = self.was_conversation = False

        facing = beh is not None and (beh["counts"][1] + beh["n_interested"]) > 0
        spoke = g.running() and g.user_spoke_t > g.started_at   # someone talked in this session
        if self.manual:
            if g.live and not g.activated:
                g.activate()
        elif self.auto and not self.paused and beh is not None:
            last_seen = beh["last_active_seen_t"]
            if nearby and spoke:
                last_seen = max(last_seen, g.user_spoke_t)     # talking counts as activity
            if g.running() and not g.activated:                # prewarm: mic held back (PREWARM_MIC)
                g.set_mic(PREWARM_MIC and facing)
                self.prewarm_lost_since = None if (nearby or spoke) else (self.prewarm_lost_since or now)
            else:
                self.prewarm_lost_since = None
            if g.activated:                                    # conversation in progress
                if now - last_seen < SESSION_END_AFTER_SEC:
                    self.ending_since = None
                else:
                    # nobody active for a while: end it, but let the robot finish its sentence first
                    self.ending_since = self.ending_since or now
                    quiet = now - PLAY_T.value > 0.8
                    if quiet or now - self.ending_since > 6.0:
                        self._end(f"ended: nobody active or talking for {SESSION_END_AFTER_SEC:.0f} s")
                        self.ended_t = now
            elif spoke and g.live:                             # they talked first: that's the conversation
                g.activate()
                self.was_conversation = True
                self.note = "conversation started by someone talking"
            elif engaged:                                      # someone active, hasn't talked yet
                if not g.running():
                    g.start(activate=False, mic=True)
                elif g.live:
                    back = beh.get("returning", False) and now - self.ended_t < FACE_MEMORY_SEC
                    self._open(beh, greet=not back)            # greeting (not for people coming back)
                    self.note = "came back within %.0f s: no new greeting" % FACE_MEMORY_SEC if back else ""
            elif g.running() and self.prewarm_lost_since is not None \
                    and now - self.prewarm_lost_since >= PREWARM_END_AFTER_SEC:
                g.stop()                                       # everyone left the picture
                self.prewarm_lost_since = None
                self.note = "prewarm ended: nobody in view"
            elif g.running() and PREWARM_MAX_SEC is not None and now - g.started_at > PREWARM_MAX_SEC \
                    and not beh.get("n_approaching", 0):
                g.stop()                                       # pre-connected but nobody talked
                self.prewarm_blocked = True
                self.note = "closed unused pre-connected session"
            elif PREWARM and nearby and not g.running() and (
                    beh.get("n_approaching", 0) > 0     # stopped and facing it: connect now, even if blocked
                    or not self.prewarm_blocked):       # any face at all: connect early
                g.start(activate=False, mic=PREWARM_MIC and facing)
                self.note = "prewarm: connected early, mic held back until someone is active"
        if g.live and g.activated:
            flush_deferred(now)
        self.vision.convo = g.activated and g.live
        self.vision.session_text = self.text(now, beh)

    def text(self, now, beh=None):
        st = self.gpt.state()
        if st == "live":
            if self.manual:
                return "conversation: LIVE (manual)"
            if self.ending_since is not None:
                return "conversation: ending (letting the robot finish)"
            last = beh["last_active_seen_t"] if beh is not None else now
            if beh is not None and beh["counts"][0] > 0 and self.gpt.user_spoke_t > self.gpt.started_at:
                last = max(last, self.gpt.user_spoke_t)
            if beh is not None and now - last >= 1.0:
                left = SESSION_END_AFTER_SEC - (now - last)
                return f"conversation: nobody active or talking, ending in {max(0.0, left):.0f}s"
            return "conversation: LIVE"
        if st == "listening":
            return "PREWARM: connected, listening (GPT-Live waits for someone to talk or become active)"
        if st == "ready":
            if self.prewarm_lost_since is not None:
                left = PREWARM_END_AFTER_SEC - (now - self.prewarm_lost_since)
                return f"PREWARM: nobody facing the robot, ending in {max(0.0, left):.0f}s"
            return "PREWARM: connected, mic off"
        if st == "connecting":
            return "session: connecting..."
        if self.paused:
            return "session: off (paused)"
        return "session: off" + ("" if self.auto else " (auto off)")


DEFERRED = collections.deque()   # low-priority notes waiting for a quiet moment: (time, text, kind)
DEFERRED_LOCK = threading.Lock() # posted from the vision thread, sent from the UI thread


def post_guidance(text, source="you", defer=False, kind=None):
    """Thread-safe. kind "arrive": sent at once, and robot audio already queued beyond
    NEWCOMER_CUT_AUDIO_SEC is dropped so the greeting comes right away. defer=True (kind "leave"):
    waits until the robot is quiet; a newer note of the same kind replaces an older waiting one, so
    GPT-Live never gets a pile of them. Everything else (your own guidance) is sent at once."""
    if defer and GUIDANCE_WAIT_FOR_PAUSE and GPT is not None and GPT.running():
        with DEFERRED_LOCK:
            if kind is not None:
                for item in [d for d in DEFERRED if d[2] == kind]:
                    DEFERRED.remove(item)
            DEFERRED.append((time.time(), text, kind))
        ui_q.put({"type": "_client.guidance", "text": text, "source": source, "sent": "pause"})
        return
    cut = NEWCOMER_CUT_AUDIO_SEC if kind == "arrive" else None
    sent = GPT.send_guidance(text, cut_audio=cut) if GPT is not None else False
    ui_q.put({"type": "_client.guidance", "text": text, "source": source, "sent": sent})


def flush_deferred(now):
    """Send waiting low-priority notes once the robot (and the person) are quiet, or they've waited
    too long."""
    with DEFERRED_LOCK:
        if not DEFERRED:
            return
        quiet = now - PLAY_T.value >= GUIDANCE_QUIET_SEC and not CONV.user_speaking(now)
        if not (quiet or now - DEFERRED[0][0] >= GUIDANCE_MAX_WAIT_SEC):
            return
        items = list(DEFERRED)
        DEFERRED.clear()
    for t, text, _ in items:
        GPT.send_guidance(text)
        ui_q.put({"type": "_client.guidance_delivered", "waited_sec": round(now - t, 1), "text": text[:120]})


def clear_deferred():
    with DEFERRED_LOCK:
        DEFERRED.clear()


GPT = None    # created in main() (multiprocessing objects must not be made at import time)


# =====================================================================
# UI
# =====================================================================

class GptPanel:
    """The GPT-Live view: status, conversation, background work, server events, guidance."""

    def __init__(self, parent, root):
        self.root = root
        self.manager = None             # SessionManager, set by the app
        self.state = "Off (waiting for someone to walk up)" if AUTO_SESSIONS else "Off (press Start)"
        self.session = {}
        self.counts = Counter()
        self.usage = "-"
        self.event_data = {}
        self.row_n = 0
        self.items = {}
        self.turn = {"You": 0, "GPT": 0}
        self.last_speaker = None
        self.status = tk.StringVar()
        self.session_var = tk.StringVar()
        self.auto_var = tk.BooleanVar(value=AUTO_SESSIONS)
        top_row = ttk.Frame(parent)
        top_row.pack(fill="x", padx=6, pady=(4, 0))
        ttk.Checkbutton(top_row, text="Auto (camera starts/stops)", variable=self.auto_var,
                        command=self.on_auto).pack(side="left")
        self.toggle = tk.Button(top_row, text="", width=14, font=("Segoe UI", 10, "bold"), fg="white",
                                command=self.on_toggle)
        self.toggle.pack(side="left", padx=8)
        ttk.Label(top_row, textvariable=self.session_var, font=("Segoe UI", 10, "bold")).pack(side="left")
        ttk.Label(parent, textvariable=self.status, anchor="w", font=("Consolas", 9),
                  wraplength=650, justify="left").pack(fill="x", padx=6, pady=(2, 4))

        guide = ttk.Frame(parent)
        guide.pack(side="bottom", fill="x", padx=6, pady=(0, 6))
        ttk.Label(guide, text="Guidance:").pack(side="left")
        self.guide_entry = ttk.Entry(guide, font=("Segoe UI", 11))
        self.guide_entry.pack(side="left", fill="x", expand=True, padx=6)
        self.guide_entry.bind("<Return>", self.on_send_guidance)
        ttk.Button(guide, text="Send", command=self.on_send_guidance).pack(side="left")

        panes = ttk.PanedWindow(parent, orient="vertical")
        panes.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        convo_frame = ttk.Frame(panes)
        panes.add(convo_frame, weight=4)
        ttk.Label(convo_frame, text="Conversation").pack(anchor="w")
        self.convo = tk.Text(convo_frame, wrap="word", state="disabled", font=("Segoe UI", 11),
                             padx=8, pady=8, height=8)
        csb = ttk.Scrollbar(convo_frame, command=self.convo.yview)
        self.convo.configure(yscrollcommand=csb.set)
        csb.pack(side="right", fill="y")
        self.convo.pack(fill="both", expand=True)
        self.convo.tag_config("You", foreground="#1a5fb4")
        self.convo.tag_config("GPT", foreground="#26a269")
        self.convo.tag_config("Error", foreground="#c01c28")
        self.convo.tag_config("Guidance", foreground="#813d9c")
        self.convo.tag_config("Vision", foreground="#0b7d7d")
        self.convo.tag_config("Timing", foreground="#9a9996")

        work_frame = ttk.Frame(panes)
        panes.add(work_frame, weight=2)
        ttk.Label(work_frame, text="Background work and sources").pack(anchor="w")
        self.work = tk.Text(work_frame, wrap="word", state="disabled", font=("Segoe UI", 10),
                            padx=8, pady=8, height=5)
        wsb = ttk.Scrollbar(work_frame, command=self.work.yview)
        self.work.configure(yscrollcommand=wsb.set)
        wsb.pack(side="right", fill="y")
        self.work.pack(fill="both", expand=True)
        self.work.tag_config("head", foreground="#813d9c", font=("Segoe UI", 10, "bold"))
        self.work.tag_config("source", foreground="#1a5fb4")
        self.work.tag_config("meta", foreground="#77767b")

        top = ttk.Frame(panes)
        panes.add(top, weight=2)
        bar_ = ttk.Frame(top)
        bar_.pack(fill="x")
        ttk.Label(bar_, text="Server events (click one for full JSON)").pack(side="left")
        self.autoscroll = tk.BooleanVar(value=True)
        self.show_audio = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar_, text="Auto-scroll", variable=self.autoscroll).pack(side="right")
        ttk.Checkbutton(bar_, text="Log audio chunks", variable=self.show_audio).pack(side="right")
        self.events = ttk.Treeview(top, columns=("time", "type", "summary"), show="headings", height=5)
        for col, w in (("time", 70), ("type", 220), ("summary", 300)):
            self.events.heading(col, text=col.capitalize())
            self.events.column(col, width=w, stretch=(col == "summary"))
        sb = ttk.Scrollbar(top, command=self.events.yview)
        self.events.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.events.pack(fill="both", expand=True)
        self.events.bind("<<TreeviewSelect>>", self.on_select)

        bottom = ttk.Frame(panes)
        panes.add(bottom, weight=1)
        ttk.Label(bottom, text="Event details").pack(anchor="w")
        self.details = tk.Text(bottom, wrap="none", font=("Consolas", 9), height=4)
        self.details.pack(fill="both", expand=True)
        self.refresh_status()

    def on_toggle(self):
        if GPT.running():
            self.manager.manual_stop()
        else:
            self.manager.manual_start()

    def on_auto(self):
        self.manager.set_auto(self.auto_var.get())

    def new_session_marker(self):
        self.session, self.usage = {}, "-"
        self.last_speaker = "Guidance"        # next speech starts a fresh line
        self.append(f"sess{time.time()}", "Guidance", "--- new GPT-Live session ---")

    # -- event pump (called from the app's poll loop) -------------------------
    def poll(self):
        try:
            for _ in range(500):
                self.handle(ui_q.get_nowait())
        except queue.Empty:
            pass
        for ev in GPT.drain():              # after local events, so the child's final status wins
            self.handle(ev)
        if not GPT.running():
            text, colour = "Start", "#26a269"
        elif GPT.activated:
            text, colour = "Stop", "#c01c28"                 # conversation running
        else:
            text, colour = "Stop (prewarm)", "#e66100"       # connected early, conversation not started
        if self.toggle.cget("text") != text or self.toggle.cget("bg") != colour:
            self.toggle.configure(text=text, bg=colour, activebackground=colour)
        self.session_var.set(self.manager.text(time.time()) + (f"   ({self.manager.note})" if self.manager.note else ""))
        self.refresh_status()

    def handle(self, ev):
        t = ev.get("type", "?")
        self.counts[t] += 1
        if t == "_client.guidance":
            who = "Vision" if ev.get("source") == "vision" else "Guidance"
            sent = ev.get("sent")
            note = "" if sent is True else ("   (sent at the next pause)" if sent == "pause"
                                             else "   (not sent: no session)")
            self.last_speaker = who
            self.append(f"guide{self.row_n}_{time.time()}", who, ev["text"] + note)
            return
        if t == "_client.timing":
            self.append(f"timing{self.row_n}_{time.time()}", "Timing", ev["text"])
            print("[timing]", ev["text"])
            return
        if t == "_client.status":
            self.state = ev["text"]
        elif t == "session.started":
            self.state = "Live"
            self.new_session_marker()
            self.session = ev.get("session", {})
        elif t == "session.updated":
            self.session = {**self.session, **ev.get("session", {})}
        elif t == "session.closed":
            self.state = "Closed"
            self.usage = json.dumps(ev.get("usage"))
        elif t in ("error", "_client.error"):
            self.state = "Error"
            self.append(f"err{self.row_n}_{time.time()}", "Error", json.dumps(ev.get("error")))

        if t == "session.input_transcript.delta":
            self.speak("You", ev.get("delta", ""))
        elif t == "session.output_transcript.delta":
            self.speak("GPT", ev.get("delta", ""))

        if t == "response.event":
            self.handle_backend(ev.get("event") or {})
        elif t == "session.delegation.created":
            self.write_work("\n--- Delegation started ---\n", "head")
            extra = {k: v for k, v in ev.items() if k not in ("type", "event_id")}
            self.write_work(json.dumps(extra) + "\n", "meta")
        elif ("delegation" in t or "commentary" in t or "thinking" in t) and t != "session.delegation.created":
            self.write_work(f"[{t}] {json.dumps({k: v for k, v in ev.items() if k not in ('type', 'event_id')})[:500]}\n", "meta")

        if t == "session.output_audio.delta" and not self.show_audio.get():
            return
        self.log_event(ev)

    def write_work(self, text, tag=None):
        self.work.config(state="normal")
        self.work.insert("end", text, tag)
        self.work.config(state="disabled")
        self.work.see("end")

    def show_source(self, a):
        url = a.get("url")
        if url:
            self.write_work(f"\n  [source] {a.get('title') or ''} {url}\n", "source")

    def handle_backend(self, inner):
        it = inner.get("type", "")
        if it.endswith("output_text.delta"):
            self.write_work(inner.get("delta", ""))
        elif it.endswith("output_text.annotation.added"):
            self.show_source(inner.get("annotation") or {})
        elif it == "response.created":
            self.write_work("\n[backend response started]\n", "meta")
        elif it == "response.output_item.added":
            item = inner.get("item") or {}
            if item.get("type") not in (None, "message"):
                self.write_work(f"\n[{item.get('type')}]\n", "meta")
        elif it == "response.output_item.done":
            item = inner.get("item") or {}
            if item.get("type") == "web_search_call":
                action = item.get("action") or {}
                q = action.get("query") or action.get("queries") or ""
                self.write_work(f"[searched] {q}\n", "meta")
            elif item.get("type") not in (None, "message", "reasoning"):
                self.write_work(f"[{item.get('type')} done] {json.dumps(item)[:500]}\n", "meta")
        elif it in ("response.completed", "response.done"):
            self.write_work("\n[backend response finished]\n", "meta")
        elif it in ("error", "response.failed"):
            self.write_work(f"\n[error] {json.dumps(inner)[:500]}\n", "meta")

    def on_send_guidance(self, _=None):
        text = self.guide_entry.get().strip()
        if not text:
            return
        self.guide_entry.delete(0, "end")
        post_guidance(text, "you")

    def speak(self, who, text):
        if self.last_speaker != who:
            self.turn[who] += 1
        self.last_speaker = who
        self.append(f"{who}_{self.turn[who]}", who, text)

    def ensure_line(self, item_id, who):
        if item_id in self.items:
            return
        self.items[item_id] = ""
        mark = f"m_{item_id}"
        self.convo.config(state="normal")
        self.convo.insert("end", f"{who}: ", who)
        self.convo.mark_set(mark, "end-1c")
        self.convo.mark_gravity(mark, "left")
        self.convo.insert("end", "\n\n")
        self.convo.mark_gravity(mark, "right")
        self.convo.config(state="disabled")

    def append(self, item_id, who, text):
        self.ensure_line(item_id, who)
        if not text:
            return
        self.items[item_id] += text
        self.convo.config(state="normal")
        self.convo.insert(f"m_{item_id}", text, who)
        self.convo.config(state="disabled")
        self.convo.see("end")

    def log_event(self, ev):
        self.row_n += 1
        iid = str(self.row_n)
        summary = json.dumps({k: v for k, v in ev.items() if k not in ("type", "event_id")})
        self.event_data[iid] = ev
        self.events.insert("", "end", iid=iid, values=(
            time.strftime("%H:%M:%S"), ev.get("type", "?"), summary[:200]))
        if self.row_n > MAX_ROWS:
            old = str(self.row_n - MAX_ROWS)
            self.events.delete(old)
            self.event_data.pop(old, None)
        if self.autoscroll.get():
            self.events.see(iid)

    def on_select(self, _):
        sel = self.events.selection()
        if sel:
            self.details.delete("1.0", "end")
            self.details.insert("1.0", json.dumps(self.event_data.get(sel[0]), indent=2))

    def refresh_status(self):
        s = self.session
        voice = ((s.get("audio") or {}).get("output") or {}).get("voice", "-")
        state = {"off": "Off", "connecting": "Connecting", "ready": "Prewarm (mic off)",
                 "listening": "Prewarm (listening)", "live": "Live"}[GPT.state()]
        if GPT.state() == "off" and GPT.last_error:
            state += f" (last error: {GPT.last_error[:70]})"
        self.status.set(
            f"{state}  |  session {s.get('id', '-')}  |  model {s.get('model', MODEL)}"
            f"  |  voice {voice}  |  events {sum(self.counts.values())}"
            f"  |  audio chunks {self.counts['session.output_audio.delta']}  |  usage {self.usage}")


class DemoApp:
    def __init__(self, root, vision):
        self.root, self.vision = root, vision
        root.title("MASSI Demo")
        root.geometry(f"{WINDOW_SIZE[0]}x{WINDOW_SIZE[1]}")
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.photos = {}
        self.screen_map = (1.0, 0, 0)      # scale, x offset, y offset of the shown robot screen

        main = ttk.PanedWindow(root, orient="horizontal")
        main.pack(fill="both", expand=True)
        left = ttk.Frame(main, width=int(WINDOW_SIZE[0] * LEFT_RIGHT_SPLIT))
        right = ttk.Frame(main, width=int(WINDOW_SIZE[0] * (1 - LEFT_RIGHT_SPLIT)))
        main.add(left, weight=3)
        main.add(right, weight=2)

        bar_ = ttk.Frame(left)
        bar_.pack(fill="x", padx=4, pady=3)
        for text, cmd in ((("Speak/listen [S]", "s"),) if not AUTO_ROLE else ()) + (("Think [T]", "t"), ("Calibrate [C]", "c"),
                          ("Reset IDs [R]", "r"), ("Eyes auto [0]", "0"), ("Normal [1]", "1"),
                          ("Happy [2]", "2")):
            ttk.Button(bar_, text=text, command=lambda c=cmd: vision.commands.put(c)).pack(side="left", padx=1)
        self.robot_label = tk.Label(bar_, text="", font=("Segoe UI", 11, "bold"), padx=8)
        self.robot_label.pack(side="right")

        # left: camera over robot screen; right: GPT-Live over the attention (depth/decision) panel
        lpanes = ttk.PanedWindow(left, orient="vertical")
        lpanes.pack(fill="both", expand=True)
        rpanes = ttk.PanedWindow(right, orient="vertical")
        rpanes.pack(fill="both", expand=True)
        gpt_frame = ttk.Frame(rpanes)
        rpanes.add(gpt_frame, weight=3)
        self.views = {}
        for name, h, panes in (("camera", LEFT_PANEL_HEIGHTS[0], lpanes), ("screen", LEFT_PANEL_HEIGHTS[1], lpanes),
                               ("attention", ATTENTION_PANEL_HEIGHT, rpanes)):
            bg = SCREEN_PREVIEW_PAD if name == "screen" else "black"
            f = tk.Frame(panes, bg=bg, height=h)
            f.pack_propagate(False)
            panes.add(f, weight=h if name != "attention" else 2)
            lbl = tk.Label(f, bg=bg)
            lbl.place(relx=0, rely=0, relwidth=1, relheight=1)
            self.views[name] = (f, lbl)
        self.views["screen"][1].bind("<Button-1>", self.on_screen_click)
        tk.Button(self.views["screen"][0], text="Full screen", command=self.toggle_fullscreen,
                  font=("Segoe UI", 9), relief="flat", bg="#3d3d3d", fg="white", activebackground="#555555",
                  activeforeground="white", padx=6, pady=1).place(x=6, y=6)
        self.full = None                   # (window, label) while the robot screen is full screen
        self.full_map = (1.0, 0, 0)
        root.bind("<Escape>", self.on_escape)
        root.bind("<F11>", lambda e: root.attributes("-fullscreen", not root.attributes("-fullscreen")))
        if WINDOW_FULLSCREEN:
            root.update_idletasks()
            root.attributes("-fullscreen", True)

        self.gpt = GptPanel(gpt_frame, root)
        self.manager = SessionManager(GPT, vision)
        self.gpt.manager = self.manager
        root.bind("<Key>", self.on_key)
        self.last_vision_frame = self.last_eye_frame = -1
        root.after(int(1000 / UI_FPS), self.poll)
        root.after(int(1000 / EYE_FPS), self.poll_screen)

    def on_escape(self, ev=None):
        """Esc: close the full-size robot screen first; if it isn't open, leave window full screen."""
        if self.full is not None:
            self.exit_fullscreen()
        else:
            self.root.attributes("-fullscreen", False)

    def on_key(self, ev):
        if isinstance(ev.widget, (tk.Entry, ttk.Entry, tk.Text)):
            return
        k = (ev.char or "").lower()
        if k in ("s", "t", "c", "r", "0", "1", "2"):
            self.vision.commands.put(k)

    def on_screen_click(self, ev):
        s, ox, oy = self.screen_map
        self.vision.screen.click((ev.x - ox) / s, (ev.y - oy) / s, time.time())

    # ----- "full screen": the robot screen fills the whole app window -----
    def toggle_fullscreen(self):
        if self.full is not None:
            self.exit_fullscreen()
            return
        cover = tk.Frame(self.root, bg=FULLSCREEN_PAD)
        cover.place(x=0, y=0, relwidth=1, relheight=1)
        lbl = tk.Label(cover, bg=FULLSCREEN_PAD, bd=0, highlightthickness=0)
        lbl.place(x=0, y=0, relwidth=1, relheight=1)
        lbl.bind("<Button-1>", self.on_full_click)
        tk.Button(cover, text="Exit full screen", command=self.exit_fullscreen, font=("Segoe UI", 8),
                  relief="flat", bg="#3d3d3d", fg="white", activebackground="#555555",
                  activeforeground="white", padx=4, pady=0).place(relx=1.0, rely=1.0, x=-4, y=-4, anchor="se")
        cover.lift()
        self.full = (cover, lbl)
        self.vision.render_panels = False  # camera/attention panels are hidden: don't draw them
        self.last_eye_frame = -1           # draw it right away

    def exit_fullscreen(self):
        if self.full is not None:
            self.full[0].destroy()
            self.full = None
            self.photos.pop("full", None)
            self.vision.render_panels = True

    def on_full_click(self, ev):
        """The volume buttons work as on the preview."""
        s, ox, oy = self.full_map
        self.vision.screen.click((ev.x - ox) / s, (ev.y - oy) / s, time.time())

    def show(self, name, img, fit=False):
        frame, lbl = self.views[name] if name != "full" else self.full
        w, h = max(1, frame.winfo_width()), max(1, frame.winfo_height())
        if fit:
            s = min(w / img.shape[1], h / img.shape[0])
            if name == "full" and FULLSCREEN_MAX_SCALE:
                s = min(s, FULLSCREEN_MAX_SCALE)
            nw, nh = max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            m = (s, (w - nw) / 2, (h - nh) / 2)      # the label centres the image
            if name == "full":
                self.full_map = m
            else:
                self.screen_map = m
        elif img.shape[1] > w or img.shape[0] > h:
            img = img[:h, :w]
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        photo = self.photos.get(name)
        if photo is not None and (photo.width(), photo.height()) == pil.size:
            photo.paste(pil)                # same size: update in place (much faster than a new image)
        else:
            photo = ImageTk.PhotoImage(pil)
            lbl.configure(image=photo)
            self.photos[name] = photo       # keep a reference or Tk drops the image

    def poll(self):
        self.gpt.poll()
        self.manager.tick(self.vision.latest()[1], time.time())
        for name in ("camera", "attention"):
            f = self.views[name][0]
            self.vision.set_size(name, f.winfo_width(), f.winfo_height())
        out, beh = self.vision.latest()
        if self.full is None and "camera" in out and self.vision.frame_no != self.last_vision_frame:
            self.last_vision_frame = self.vision.frame_no
            self.show("camera", out["camera"])
            self.show("attention", out["attention"])
        elif "camera" not in out and self.vision.status != "running":
            self.robot_label.configure(text=self.vision.status, fg="#c01c28")
        if beh:
            w = beh["wave"]
            if w["state"] == "wave":
                self.robot_label.configure(text=f"WAVING at #{w['id']}", fg="#c01c28")
            elif w["state"] == "soon":
                self.robot_label.configure(text=f"wave in {w['left']:.1f}s", fg="#e66100")
            elif beh["greet_id"] is not None:
                self.robot_label.configure(text=f"greeting #{beh['greet_id']}", fg="#1a5fb4")
            else:
                self.robot_label.configure(
                    text="in conversation" if beh["convo"] else "idle", fg="#26a269" if beh["convo"] else "#77767b")
        self.root.after(int(1000 / UI_FPS), self.poll)

    def poll_screen(self):
        """Robot screen at EYE_FPS (the eye animator draws it in its own thread)."""
        t0 = time.perf_counter()
        img, n = self.vision.anim.latest()
        if img is not None and n != self.last_eye_frame:
            self.last_eye_frame = n
            if self.full is not None:
                self.show("full", img, fit=True)   # full screen: skip the hidden preview
            else:
                self.show("screen", img, fit=True)
        fps = FULLSCREEN_FPS if self.full is not None else EYE_FPS
        spent = (time.perf_counter() - t0) * 1000
        self.root.after(max(1, int(1000 / fps - spent)), self.poll_screen)

    def on_close(self):
        """Stop the camera and auto sessions, then let any session close cleanly (session.close)."""
        self.vision.running = False
        self.vision.anim.running = False
        self.manager.auto = False
        self.gpt.state = "Closing..."
        GPT.stop()
        self.root.after(100, self.finish_close, time.time())

    def finish_close(self, t0):
        GPT.drain()
        if not GPT.closing or time.time() - t0 > 8:
            for proc, _ in GPT.closing:
                proc.terminate()
            self.root.destroy()
        else:
            self.root.after(100, self.finish_close, t0)


def main():
    global GPT, VOLUME, PLAY_T
    mp.freeze_support()
    # Start GPT-Live processes fresh ("spawn") instead of copying this process ("fork", the Linux
    # default): copying a process that already runs camera/depth/torch threads can freeze the copy.
    # Windows always uses spawn, so this only changes Linux (e.g. the Raspberry Pi).
    mp.set_start_method("spawn", force=True)
    if sys.platform.startswith("linux") and "XDG_RUNTIME_DIR" not in os.environ:
        run_dir = f"/run/user/{os.getuid()}"   # started over SSH: let audio find the desktop's PipeWire
        if os.path.isdir(run_dir):
            os.environ["XDG_RUNTIME_DIR"] = run_dir
    set_system_volume(SYSTEM_VOLUME_PERCENT)
    VOLUME = mp.Value("d", VOLUME_START)       # shared with the GPT-Live audio process
    PLAY_T = mp.Value("d", 0.0)
    GPT = GptSession()
    make_dpi_aware()
    vision = VisionWorker(post_guidance)
    vision.start()

    root = tk.Tk()
    DemoApp(root, vision)
    root.mainloop()
    vision.running = False
    vision.join(timeout=2)


if __name__ == "__main__":
    main()
