from django.db import models
from django.contrib.auth.hashers import make_password, check_password


# Create your models here.
from django.db import models


# Custom user model that extends Django's capabilities while maintaining
# existing fields. Passwords are hashed using Django's make_password.
class UserRegistrationModel(models.Model):
    name = models.CharField(max_length=100)
    loginid = models.CharField(unique=True, max_length=100, help_text="Used for login")
    password = models.CharField(max_length=128, help_text="Hashed password")
    mobile = models.CharField(unique=True, max_length=100)
    email = models.CharField(unique=True, max_length=100)
    locality = models.CharField(max_length=100)
    address = models.CharField(max_length=1000)
    city = models.CharField(max_length=100)
    state = models.CharField(max_length=100)
    status = models.CharField(max_length=100, default="pending")

    def __str__(self):
        return self.loginid

    # Property to check password validity using Django's check_password
    def check_password(self, raw_password):
        return check_password(raw_password, self.password)

    # Save method that automatically hashes the password
    def save(self, *args, **kwargs):
        if self.password and not self.password.startswith('django.contrib.auth.hashers.make_password'):
            self.password = make_password(self.password)
        super().save(*args, **kwargs)

    class Meta:
        db_table = 'UserRegistrations'