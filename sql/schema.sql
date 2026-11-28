-- SQLite table structure used for Project 15.
-- Price is in INR; Area is in square feet. Binary codes are preserved as supplied.
CREATE TABLE IF NOT EXISTS properties (
    Price INTEGER NOT NULL CHECK (Price > 0),
    Area INTEGER NOT NULL CHECK (Area > 0),
    Location TEXT NOT NULL,
    "No. of Bedrooms" INTEGER NOT NULL,
    "New/Resale" INTEGER,
    Gymnasium INTEGER,
    "Lift Available" INTEGER,
    "Car Parking" INTEGER,
    "Maintenance Staff" INTEGER,
    "24x7 Security" INTEGER,
    "Children's Play Area" INTEGER,
    Clubhouse INTEGER,
    Intercom INTEGER,
    "Landscaped Gardens" INTEGER,
    "Indoor Games" INTEGER,
    "Gas Connection" INTEGER,
    "Jogging Track" INTEGER,
    "Swimming Pool" INTEGER,
    Amenity_Count INTEGER
);
