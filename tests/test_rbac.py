import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import authentication
import authorization
from authentication import AuthError
from authorization import AuthorizationError


class RbacTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        patcher = patch.object(authentication, "DB_PATH", Path(self.tmp.name) / "users.db")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

        self.admin = authentication.create_user("admin1", "adminpass1", "Admin")
        self.hr = authentication.create_user("hr1", "hrpassword1", "HR")
        self.it = authentication.create_user("it1", "itpassword1", "IT")
        self.emp = authentication.create_user("emp1", "emppassword1", "Employee")

    def user(self, user_id, role="Employee"):
        return {"id": user_id, "username": "x", "role": role}

    # --- passwords -------------------------------------------------------
    def test_password_is_hashed_not_plain(self):
        with authentication._db() as conn:
            stored = conn.execute("SELECT password_hash FROM users WHERE id = ?", (self.hr,)).fetchone()[0]
        self.assertNotIn("hrpassword1", stored)
        self.assertTrue(stored.startswith("$2"))  # bcrypt format

    def test_login_success_and_failure(self):
        user = authentication.authenticate("hr1", "hrpassword1")
        self.assertEqual(user["role"], "HR")
        self.assertNotIn("password_hash", user)
        with self.assertRaises(AuthError):
            authentication.authenticate("hr1", "wrong-password")
        with self.assertRaises(AuthError):
            authentication.authenticate("nobody", "whatever123")

    def test_same_message_for_unknown_user_and_bad_password(self):
        messages = set()
        for name, password in [("hr1", "wrong-password"), ("nobody", "wrong-password")]:
            try:
                authentication.authenticate(name, password)
            except AuthError as error:
                messages.add(str(error))
        self.assertEqual(len(messages), 1)

    def test_lockout_after_repeated_failures(self):
        for _ in range(authentication.MAX_FAILED_ATTEMPTS):
            with self.assertRaises(AuthError):
                authentication.authenticate("hr1", "wrong-password")
        with self.assertRaises(AuthError) as context:
            authentication.authenticate("hr1", "hrpassword1")  # correct, but locked
        self.assertIn("Too many", str(context.exception))

    def test_password_rules(self):
        with self.assertRaises(ValueError):
            authentication.create_user("shortpw", "short", "Employee")
        with self.assertRaises(ValueError):
            authentication.create_user("longpw", "a" * 73, "Employee")
        with self.assertRaises(ValueError):
            authentication.create_user("badrole", "password123", "Superuser")
        with self.assertRaises(ValueError):
            authentication.create_user("hr1", "password123", "HR")  # duplicate

    # --- permissions -----------------------------------------------------
    def test_read_permissions_per_role(self):
        self.assertEqual(authorization.allowed_departments(self.user(self.admin)), ["HR", "IT", "General"])
        self.assertEqual(authorization.allowed_departments(self.user(self.hr)), ["HR", "General"])
        self.assertEqual(authorization.allowed_departments(self.user(self.it)), ["IT", "General"])
        self.assertEqual(authorization.allowed_departments(self.user(self.emp)), ["General"])

    def test_forged_role_in_dictionary_is_ignored(self):
        forged = {"id": self.emp, "username": "emp1", "role": "Admin"}
        self.assertEqual(authorization.allowed_departments(forged), ["General"])
        with self.assertRaises(AuthorizationError):
            authorization.require_admin(forged)

    def test_missing_or_invalid_user_is_rejected(self):
        for bad in (None, {}, {"role": "Admin"}, {"id": "1"}, {"id": 99999}):
            with self.assertRaises(AuthorizationError):
                authorization.allowed_departments(bad)

    def test_disabled_user_loses_access(self):
        authentication.set_user_active("hr1", False)
        with self.assertRaises(AuthorizationError):
            authorization.allowed_departments(self.user(self.hr))
        with self.assertRaises(AuthError):
            authentication.authenticate("hr1", "hrpassword1")

    def test_upload_permissions(self):
        authorization.require_upload_permission(self.user(self.hr), "HR")
        authorization.require_upload_permission(self.user(self.hr), "General")
        authorization.require_upload_permission(self.user(self.admin), "IT")
        for user_id, department in [(self.hr, "IT"), (self.it, "HR"), (self.emp, "General")]:
            with self.assertRaises(AuthorizationError):
                authorization.require_upload_permission(self.user(user_id), department)
        with self.assertRaises(AuthorizationError):  # unknown department
            authorization.require_upload_permission(self.user(self.admin), "Finance")

    def test_only_admin_passes_require_admin(self):
        authorization.require_admin(self.user(self.admin))
        for user_id in (self.hr, self.it, self.emp):
            with self.assertRaises(AuthorizationError):
                authorization.require_admin(self.user(user_id))


if __name__ == "__main__":
    unittest.main()