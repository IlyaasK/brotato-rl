extends SceneTree
# Engine oracle for the NPC detector lag: a PHYSICS-BODY-driven Area2D (the shape
# an evil_mob's ItemPickUpArea / a Lootworm's zones have) versus a static gold.
#
# The point it settles: a body's integrated transform is written back into its
# Node -- and therefore into every child Area2D's transform -- only at the NEXT
# frame's flush_queries (state.h:838-853), so the overlap a frame's step finds
# pairs the NPC's Area2D at its NODE-VISIBLE (one step old) pose with the item's
# own current pose. At the next flush, body synchronization advances the Node
# before the area callback reads it; the callback pose is not the detection pose.
#
# Scene: a RigidBody2D MODE_CHARACTER (entity.tscn mode=2) with custom_integrator,
# gravity/damp 0, can_sleep false, a body circle and a child ItemPickUpArea
# (Area2D layer 0 / mask 96, CollisionShape2D CircleShape2D r30 at (0,-10)); a
# static gold Area2D (layer 64, monitorable, monitoring off, box half extents 16)
# parked at (100,-10) -- level with the pickup circle.  The body walks +x at
# 450 px/s (7.5 px per 60 Hz step) from x=0.
#
# |x_circle - 100| <= 30 + 16 = 46 overlaps, so the step whose Node-visible pose
# is 60 (body pose 7.5*n, node pose 7.5*(n-1)) is the first to see it. On the next
# flush, the callback prints Node pose 67.5. The relative callback-frame assertion
# below distinguishes detection at the old pose from detection at the body pose.
#
# Run (from the repository root; drop xvfb-run when a display exists):
#   xvfb-run -a -s "-screen 0 1280x720x24" ~/tools/bin/godot-3.7-dev1 \
#     --path tests/brotato_physics_project --no-window --fixed-fps 60 \
#     --disable-audio --script "$PWD/tests/brotato_pickup_mob_lag.gd"
#
# Exit code 0 = callback timing and synchronized Node pose match the engine.

class Walker:
	extends RigidBody2D
	var hits = []
	var first_move_frame = 0
	var last_x = 0.0
	func _ready():
		mode = RigidBody2D.MODE_CHARACTER
		mass = 1.0
		custom_integrator = true
		gravity_scale = 0.0
		linear_damp = 0.0
		angular_damp = 0.0
		can_sleep = false
		collision_layer = 4
		collision_mask = 0
		var body_shape = CollisionShape2D.new()
		var circle = CircleShape2D.new()
		circle.radius = 20.0
		body_shape.shape = circle
		add_child(body_shape)
		var pickup = Area2D.new()
		pickup.collision_layer = 0
		pickup.collision_mask = 96
		var shape = CollisionShape2D.new()
		var zone = CircleShape2D.new()
		zone.radius = 30.0
		shape.shape = zone
		shape.position = Vector2(0, -10)
		pickup.add_child(shape)
		add_child(pickup)
		pickup.connect("area_entered", self, "entered")
		self.set_meta("pickup", pickup)
	func entered(_area):
		var pickup = get_meta("pickup")
		hits.append({"frame": Engine.get_physics_frames(), "node_x": global_position.x,
			"area_x": pickup.global_position.x})
	func _integrate_forces(state):
		if first_move_frame == 0 and global_position.x != 0.0:
			# the pose visible here was produced by the PREVIOUS frame's step.
			first_move_frame = Engine.get_physics_frames() - 1
		state.linear_velocity = Vector2(450.0, 0.0)

func _initialize():
	call_deferred("_run")

func _run():
	var root = Node2D.new()
	get_root().add_child(root)
	var gold = Area2D.new()
	gold.collision_layer = 64
	gold.collision_mask = 0
	gold.monitoring = false
	gold.monitorable = true
	gold.position = Vector2(100, -10)
	var box = CollisionShape2D.new()
	var rect = RectangleShape2D.new()
	rect.extents = Vector2(16, 16)
	box.shape = rect
	gold.add_child(box)
	root.add_child(gold)
	var walker = Walker.new()
	walker.position = Vector2(0, 0)
	root.add_child(walker)
	for frame in range(24):
		yield(self, "physics_frame")

	print("hits: ", JSON.print(walker.hits))
	var failures = 0
	# The overlap needs |area_x - 100| <= 46.  The step that FIRST sees it does so
	# through the NPC's NODE-visible pose (one integration behind the body): with
	# the body's first move in frame m, body x after step(k) is 7.5*(k-m+1) and the
	# Node pose that step(k) tests is 7.5*(k-m), so 7.5*(k-m) >= 54 first at
	# k-m == 8... and the callback lands on the flush of the NEXT frame.  So: the
	# callback frame is first_move_frame + 9 and the pose it prints is the
	# flush-moment Node value, i.e. the body's post-step pose 9*7.5 = 67.5 -- one
	# step AHEAD of the 60 the detection actually used, which is what the sim's
	# entry pass reads from ehx.
	if walker.hits.size() != 1:
		print("  FAIL: expected exactly one area_entered, got ", walker.hits.size())
		failures += 1
	else:
		var hit = walker.hits[0]
		if int(hit["frame"]) != int(walker.first_move_frame) + 9:
			print("  FAIL: fired on physics_frame ", hit["frame"], ", expected first_move_frame+9 = ",
				int(walker.first_move_frame) + 9)
			failures += 1
		if abs(float(hit["node_x"]) - 67.5) > 1e-3:
			print("  FAIL: fired with the NPC Node at ", hit["node_x"],
				", expected 67.5 (the flush-moment pose)")
			failures += 1
	if failures:
		print("mob detector-lag oracle: FAILED (", failures, " checks)")
		quit(1)
		return
	print("mob detector-lag oracle: OK")
	quit(0)
