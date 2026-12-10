"""Evaluation stops and tracking quality are separate from physical fall detection."""
from math import fsum, sqrt

DEFAULT_PROFILE = 'jump_tracking_v2'
PROFILES = {
    'strict_v1': {'height_stop_enabled': True},
    'height_diagnostic_v1': {'height_stop_enabled': False},
    'jump_tracking_v2': {'height_stop_enabled': False},
}


# Each active head joint must meet both RMSE limits over the measured rollout.
HEAD_RMSE_LIMITS = {'position_error_rad': 0.20, 'velocity_error_rad_s': 2.0}


def head_tracking_policy(joints):
    return dict(joints=sorted(joints), rmse_limits=HEAD_RMSE_LIMITS.copy(), ranking_version=1)


def head_tracking(rows, joints):
    rmse = {name: {
        field: sqrt(fsum(row['head'][name][field] ** 2 for row in rows) / len(rows))
        for field in HEAD_RMSE_LIMITS
    } for name in joints} if rows else {}
    ratio = max((value / HEAD_RMSE_LIMITS[field]
                 for fields in rmse.values() for field, value in fields.items()), default=None)
    return dict(head_rmse=rmse, head_tracking_ratio=ratio,
                head_tracking_passed=ratio is not None and ratio <= 1.0)


def assess(height_error, tilt_error, term_height, term_tilt, profile):
    if profile not in PROFILES:
        raise ValueError('Unknown evaluation termination profile: ' + profile)
    height = bool(height_error > term_height)
    tilt = bool(tilt_error > term_tilt)
    stopped = tilt or (PROFILES[profile]['height_stop_enabled'] and height)
    return dict(height_violation=height, tilt_violation=tilt,
                tracking_violation=height or tilt, failed=stopped,
                termination_reason=('tilt_tracking_deviation' if tilt else
                                    'height_tracking_deviation' if stopped else None))


def summarize(rows, expected_steps, control_dt, *, head_joints=()):
    stopped = any(row['failed'] for row in rows)
    completed = len(rows) == expected_steps and not stopped
    head = head_tracking(rows, head_joints) if head_joints else {}
    body_tracking_passed = not any(row['tracking_violation'] for row in rows)
    tracking_passed = body_tracking_passed and head.get('head_tracking_passed', True)
    reason = rows[-1].get('termination_reason') if stopped and rows else None
    reason = reason or ('reference_end' if completed else 'step_limit')
    outcome = ('tilt_tracking_termination' if reason == 'tilt_tracking_deviation' else
               'height_tracking_termination' if reason == 'height_tracking_deviation' else
               'completed_with_tracking_deviation' if completed and not tracking_passed else
               'completed' if completed else 'step_limit')
    if head:
        head.update(body_tracking_passed=body_tracking_passed,
                    head_tracking_policy=head_tracking_policy(head_joints))
    return dict(completed=completed, failed=stopped, termination_reason=reason,
                outcome=outcome, tracking_criteria_passed=tracking_passed,
                # Rzz tracking error is a proxy, not a contact-based fall detector.
                physical_fall_detected=None,
                height_violation_frames=sum(row['height_violation'] for row in rows),
                height_violation_seconds=sum(row['height_violation'] for row in rows)*control_dt,
                max_height_error_m=max((row['height_error_m'] for row in rows), default=0.), **head)
