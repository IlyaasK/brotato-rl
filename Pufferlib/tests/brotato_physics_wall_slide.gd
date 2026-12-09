extends SceneTree
# Engine oracle for the top-wall tangent slide (the tick-163 divergence).
#
# Reproduces the exact player the recovered game builds -- RigidBody2D
# MODE_KINEMATIC, CircleShape2D radius 24 at offset (0,-12), collision layer 2 /
# mask 130, no gravity/damp, friction 0, bounce 0, custom_integrator -- against
# the four arena walls my_tile_map_limits.gd generates, and drives it with
# unit.gd:135-155 verbatim (test_motion, add result.motion, slide on
# `is_colliding`).
#
# The point this pins: unit.gd:148's `is_colliding` is the SCRIPT-LEVEL
# test_motion (RigidBody2D::_test_motion, scene/2d/physics_body_2d.cpp:359-375),
# NOT the server's own `collided` return:
#
#     bool colliding = Physics2DServer::body_test_motion(...);
#     if (colliding) { return (r->collision_safe_fraction < 1.0); }
#     else return false;
#
# At the wall pin (an up-push equilibrium at y = 36.066345) a TANGENT move of
# (7.5, 0) still reports the resting contact from STEP 3, so the server's
# `collided` is true and the STEP-1 recovery rides result.motion -- but the
# STEP-2 cast sweeps the whole p_motion untouched, so collision_safe_fraction is
# exactly 1.0 and the script reads FALSE.  The slide call must therefore be
# SKIPPED: one call, x advances 7.5 px, and y advances only by the recovery.
#
# Uses the real Godot 3 physics server.  No game assets required.
# `--path` makes res:// the fixture project, so pass the script by ABSOLUTE
# path (the same way tests/brotato_physics_compare.py invokes the other
# fixture); run from the repository root:
#   xvfb-run -a -s "-screen 0 1280x720x24" ~/tools/bin/godot-3.7-dev1 \
#     --path tests/brotato_physics_project --no-window --fixed-fps 60 \
#     --disable-audio --script "$PWD/tests/brotato_physics_wall_slide.gd"
# (drop the xvfb-run wrapper when DISPLAY/WAYLAND_DISPLAY is set.)
#
# Exit code 0 = the engine reports the script verdict the core must model.

class Driver:
	extends RigidBody2D
	const UP_VELOCITY = Vector2(0, -450)
	const TANGENT_VELOCITY = Vector2(450, 0)
	var up_frames = 60
	var frame = 0
	var phase = "up"
	var attitude = UP_VELOCITY
	var rows = []
	func _physics_process(delta):
		# The node owns the schedule: _physics_process runs on the engine's
		# clock, so a counter here cannot be offset from the recorded rows.
		if frame == up_frames:
			phase = "tangent"
			attitude = TANGENT_VELOCITY
		frame += 1
		var row = {"phase": phase, "pos0": [global_position.x, global_position.y], "calls": 1}
		var result = Physics2DTestMotionResult.new()
		var collided = test_motion(attitude * delta, true, 0.08, result)
		global_position += result.motion
		row["is_colliding"] = collided
		row["server_motion"] = [result.motion.x, result.motion.y]
		row["server_normal"] = [result.collision_normal.x, result.collision_normal.y]
		row["server_depth"] = result.collision_depth
		row["server_safe_fraction"] = result.collision_safe_fraction
		if collided:
			var slide = attitude.slide(result.collision_normal)
			test_motion(slide * delta, true, 0.08, result)
			global_position += result.motion
			row["calls"] = 2
			row["slide_motion"] = [result.motion.x, result.motion.y]
		row["pos1"] = [global_position.x, global_position.y]
		rows.append(row)
	func _integrate_forces(state):
		state.transform.origin = global_position

const UP_FRAMES = 60
const TANGENT_FRAMES = 24
const PIN_Y = 36.066345
const RAW = 7.5            # 450 px/s * 1/60
const PIN_RECOVERY = 0.008404

var driver
var failures = 0

func check(cond, msg):
	if not cond:
		failures += 1
		printerr("  FAIL: ", msg)

func _initialize():
	call_deferred("_run")

func walls(root):
	# my_tile_map_limits.gd:12-43 -- ONE StaticBody2D, four CollisionShape2D
	# rectangles, depth 4 * Utils.TILE_SIZE = 256.
	var limits = StaticBody2D.new()
	limits.collision_layer = 128
	limits.collision_mask = 0
	root.add_child(limits)
	var depth = 256.0
	var w = 2048.0
	var h = 1536.0
	for spec in [
		[Vector2(w / 2, -depth / 2), Vector2(w + 2 * depth, depth)],  # top
		[Vector2(w / 2, h + depth / 2), Vector2(w + 2 * depth, depth)],
		[Vector2(-depth / 2, h / 2), Vector2(depth, h + 2 * depth)],
		[Vector2(w + depth / 2, h / 2), Vector2(depth, h + 2 * depth)],
	]:
		var shape = RectangleShape2D.new()
		shape.extents = spec[1] / 2.0
		var collision = CollisionShape2D.new()
		collision.shape = shape
		limits.add_child(collision)
		collision.global_position = spec[0]

func _run():
	var root = Node2D.new()
	get_root().add_child(root)
	walls(root)

	driver = Driver.new()
	driver.mode = RigidBody2D.MODE_KINEMATIC
	driver.position = Vector2(1024, PIN_Y)
	driver.mass = 1.0
	driver.custom_integrator = true
	driver.gravity_scale = 0.0
	driver.linear_damp = 0.0
	driver.angular_damp = 0.0
	driver.can_sleep = false
	driver.collision_layer = 2
	driver.collision_mask = 130
	var material = PhysicsMaterial.new()
	material.friction = 0.0
	material.bounce = 0.0
	driver.physics_material_override = material
	# player.tscn:1236-1239 -- the body circle: radius 24 at position (0,-12).
	var collision = CollisionShape2D.new()
	var circle = CircleShape2D.new()
	circle.radius = 24.0
	collision.shape = circle
	collision.position = Vector2(0, -12)
	driver.add_child(collision)
	root.add_child(driver)

	print("engine: ", Engine.get_version_info()["string"])
	for frame in range(UP_FRAMES + TANGENT_FRAMES):
		yield(self, "physics_frame")

	var up = []
	var tangent = []
	for i in range(driver.rows.size()):
		var row = driver.rows[i]
		print(JSON.print({"i": i, "row": row}))
		if row["phase"] == "up":
			up.append(row)
		else:
			tangent.append(row)

	var pin = up[up.size() - 1]
	check(abs(pin["pos1"][0] - 1024.0) < 1e-3, "the up-push pins x at 1024")
	check(abs(pin["pos1"][1] - PIN_Y) < 1e-3, "the up-push pins y at 36.066345")
	check(pin["is_colliding"], "the up-push reads as colliding (safe_fraction < 1)")
	check(pin["calls"] == 2, "the up-push runs the slide call (its slide is zero)")
	check(pin["server_safe_fraction"] < 1.0,
		"the up-push cast stops short, so the script verdict is true")

	var first = tangent[0]
	check(first["calls"] == 1,
		"the first tangent frame runs exactly ONE test_motion (script verdict false)")
	check(not first["is_colliding"],
		"the first tangent frame's is_colliding is false even though the server collided")
	check(first["server_depth"] > 0.0,
		"the server still reported a resting contact (collision_depth > 0)")
	check(first["server_safe_fraction"] == 1.0,
		"the completed cast leaves collision_safe_fraction at exactly 1.0")
	check(first["server_normal"][0] == 0.0 and first["server_normal"][1] == 1.0,
		"the resting contact normal is the wall normal (0,1)")
	check(abs(first["server_motion"][0] - RAW) < 1e-4, "the tangent frame's x is the raw motion")
	check(abs(first["server_motion"][1] - PIN_RECOVERY) < 5e-5,
		"the tangent frame's y is only the STEP-1 recovery (0.008404)")
	var dx = first["pos1"][0] - first["pos0"][0]
	check(abs(dx - RAW) < 1e-3, "the tangent frame advances x 7.5 px, not 15")

	var prev = first["pos1"]
	for i in range(1, tangent.size()):
		var row = tangent[i]
		check(row["calls"] == 1, "every later tangent frame runs one call")
		check(abs(row["pos1"][0] - prev[0] - RAW) < 1e-3, "every later tangent frame advances x 7.5 px")
		prev = row["pos1"]
	var gap = tangent[tangent.size() - 1]["pos1"][1] - 36.0  # py + (0,-12) - 24 - wall face 0
	check(gap > 0.075 and gap < 0.077, "the tangent slide settles on the recovery asymptote")

	if failures:
		printerr("wall-slide oracle: FAILED (", failures, " checks)")
		quit(1)
		return
	print("wall-slide oracle: OK")
	quit(0)
