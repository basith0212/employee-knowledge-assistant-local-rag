"""
Authorization: what is this person allowed to do?

Rule: the role in the `user` dictionary passed to these functions is IGNORED.
Only the user's id is used, and the real role is re-read from the trusted
users database every time. Changing the dictionary cannot grant more access.
"""
from authentication import ROLES, get_user_by_id

# Which departments each role may READ.
ROLE_PERMISSIONS = {
    "Admin": ["HR", "IT", "General"],
    "HR": ["HR", "General"],
    "IT": ["IT", "General"],
    "Employee": ["General"],
}

# Which departments each role may UPLOAD to. Employees cannot upload.
UPLOAD_PERMISSIONS = {
    "Admin": ["HR", "IT", "General"],
    "HR": ["HR", "General"],
    "IT": ["IT", "General"],
    "Employee": [],
}

assert set(ROLE_PERMISSIONS) == set(UPLOAD_PERMISSIONS) == set(ROLES)


class AuthorizationError(PermissionError):
    """Raised when a user is not logged in or not allowed to do something."""


def resolve_user(user) -> dict:
    """
    Turn whatever the caller passed into a TRUSTED user record.
    Only user["id"] is used; username and role come from the database.
    """
    if not isinstance(user, dict) or not isinstance(user.get("id"), int):
        raise AuthorizationError("You must be logged in.")

    trusted = get_user_by_id(user["id"])
    if trusted is None:
        raise AuthorizationError("Account not found or disabled.")
    if trusted["role"] not in ROLE_PERMISSIONS:
        raise AuthorizationError("Unknown role.")  # fail closed
    return trusted


def allowed_departments(user) -> list[str]:
    """Departments this user may read, based on the trusted role."""
    return list(ROLE_PERMISSIONS[resolve_user(user)["role"]])


def require_upload_permission(user, department: str) -> dict:
    """Returns the trusted user, or raises AuthorizationError."""
    trusted = resolve_user(user)
    if department not in UPLOAD_PERMISSIONS[trusted["role"]]:
        raise AuthorizationError(
            f"Your role ({trusted['role']}) cannot upload to '{department}'."
        )
    return trusted


def require_admin(user) -> dict:
    """Returns the trusted user, or raises AuthorizationError."""
    trusted = resolve_user(user)
    if trusted["role"] != "Admin":
        raise AuthorizationError("Only an Admin can do this.")
    return trusted