extends SceneTree
# Engine oracle for the MOVING-PLAYER item pickup query: which frame does the
# flushed ItemPickupArea overlap land on when the PLAYER is the thing moving?
#
# Mirrors tests/test_brotato_core.cpp's moving-player case exactly:
#   - the pickup is player.tscn's ItemPickupArea: an Area2D (collision_layer 0,
#     collision_mask 96 = item layer 32 | gold layer 64) whose CollisionShape2D is
#     a CircleShape2D radius 32 at position (0,-24), attached to a driver Node2D
#     at (1024,768) that walks right at 450 px/s = 7.5 px per 60 Hz physics frame
#     in _physics_process, exactly like unit.gd's own movement;
#   - the gold is item.tscn's Area2D: collision_layer 64, monitorable,
#     monitoring off, with a RectangleShape2D half extents 16, parked at
#     (1148, 744) -- the pickup circle's own height (768 + (0,-24) = 744) -- and
#     never moved.
#
# Main::iteration runs, per physics frame:
#     Physics2DServer::sync(); flush_queries();   <- the area callback fires HERE
#     MainLoop::iteration()  -> every node's _physics_process (the pickup moves)
#     Physics2DServer::step() -> the overlap is COMPUTED here
# so the callback the player's area fires at frame F reads the pose its step
# (F-1) saw: the frame-F START-of-frame pose.  The pickup's x after frame 11 is
# 1024 + 7.5*11 = 1106.5, whose box face is 1148 - 16 - 1106.5 = 25.5 px from the
# circle centre -- inside r 32; after frame 10 it is 1099, whose face is 33 px
# away -- outside.  The callback must therefore fire on physics_frame 12, with the
# pickup still at 1106.5.  Sampling the pose AFTER the frame's movement fires one
# frame earlier (frame 11), which is exactly the core regression's failure mode.
#
# Run (from the repository root; drop xvfb-run when DISPLAY/WAYLAND_DISPLAY is set):
#   xvfb-run -a -s "-screen 0 1280x720x24" ~/tools/bin/godot-3.7-dev1 \
#     --path tests/brotato_physics_project --no-window --fixed-fps 60 \
#     --disable-audio --script "$PWD/tests/brotato_pickup_moving_player.gd"
#
# Exit code 0 = the engine fires on the expected frame with the expected pose.

class Driver:
	extends Node2D
	var gold
	var hits = []
	var first_move_frame = 0
	func _ready():
		var pickup = Area2D.new()
		pickup.collision_layer = 0
		pickup.collision_mask = 96
		var shape = CollisionShape2D.new()
		var circle = CircleShape2D.new()
		circle.radius = 32.0
		shape.shape = circle
		shape.position = Vector2(0, -24)
		pickup.add_child(shape)
		add_child(pickup)
		pickup.connect("area_entered", self, "entered")
		self.set_meta("pickup", pickup)
		gold = Area2D.new()
		gold.collision_layer = 64
		gold.collision_mask = 0
		gold.monitoring = false
		gold.monitorable = true
		# the driver sits at (1024,768); the gold is parked at world (1148,744),
		# i.e. on the pickup circle's own height (768 + (0,-24)).
		gold.position = Vector2(124, -24)
		var box = CollisionShape2D.new()
		var rect = RectangleShape2D.new()
		rect.extents = Vector2(16, 16)
		box.shape = rect
		gold.add_child(box)
		add_child(gold)
	func entered(_area):
		var pickup = get_meta("pickup")
		hits.append({"frame": Engine.get_physics_frames(), "x": pickup.global_position.x})
	func _physics_process(_delta):
		# 450 px/s * 1/60 == unit.gd's own per-frame player motion.
		if first_move_frame == 0:
			first_move_frame = Engine.get_physics_frames()
		get_meta("pickup").position.x += 7.5

func _initialize():
	call_deferred("_run")

func _run():
	var driver = Driver.new()
	driver.position = Vector2(1024, 768)
	get_root().add_child(driver)
	for frame in range(20):
		yield(self, "physics_frame")

	print("hits: ", JSON.print(driver.hits))
	var failures = 0
	# The driver's first movement frame depends on when the scene was installed,
	# so the assertion is the RELATIVE frame: the flushed overlap lands exactly 11
	# movements after the first one (the pose after 11 steps of 7.5 px is 1106.5,
	# whose box face is 25.5 px from the circle centre; after 10 it is 1099, whose
	# face is 33 px away -- outside r 32).
	if driver.hits.size() != 1:
		print("  FAIL: expected exactly one area_entered, got ", driver.hits.size())
		failures += 1
	else:
		var hit = driver.hits[0]
		if int(hit["frame"]) != int(driver.first_move_frame) + 11:
			print("  FAIL: fired on physics_frame ", hit["frame"], ", expected first_move_frame+11 = ",
				int(driver.first_move_frame) + 11)
			failures += 1
		if abs(float(hit["x"]) - 1106.5) > 1e-3:
			print("  FAIL: fired with the pickup at ", hit["x"],
				", expected 1106.5 (the pre-movement pose of the fire frame)")
			failures += 1
		if driver.gold.global_position != Vector2(1148, 744):
			print("  FAIL: the gold was not parked at (1148,744)")
			failures += 1
	if failures:
		print("moving-player pickup oracle: FAILED (", failures, " checks)")
		quit(1)
		return
	print("moving-player pickup oracle: OK")
	quit(0)
